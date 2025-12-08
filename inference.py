import pandas as pd
import numpy as np
from tqdm import tqdm
import os
import glob

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

# train.py에서 필요한 클래스와 함수 import
from train import (
    TransformerDecoderModel,
    load_all_episodes,
    load_vocab_info,
    load_match_info,
    MATCH_INFO_PATH
)

# 하이퍼파라미터 (train.py와 동일하게)
TRAIN_DIR = "./data/train"
TEST_DIR = "./data/test"
BATCH_SIZE = 32
D_MODEL = 384  # train.py와 동일
NHEAD = 8
NUM_LAYERS = 6  # train.py와 동일
DIM_FEEDFORWARD = 768  # train.py와 동일
DROPOUT = 0.1
MAX_SEQ_LEN = 512
N_FOLDS = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", DEVICE)


def load_test_episode_sequence(filepath, vocab_info, match_info_dict=None):
    """
    테스트 에피소드 CSV 파일을 읽어서 각 이벤트 단위로 변환
    test 데이터에는 end_x, end_y가 있지만 마지막 이벤트의 end_x, end_y는 예측해야 함
    
    Returns:
        dict with features for each event
    """
    df = pd.read_csv(filepath)
    df = df.sort_values("time_seconds").reset_index(drop=True)
    
    if len(df) < 1:
        return None
    
    # 파일 경로에서 game_id 추출 (예: data/test/126283/126283_1.csv -> 126283)
    game_id = int(os.path.basename(os.path.dirname(filepath)))
    
    # match_info에서 해당 game_id의 정보 가져오기
    if match_info_dict is not None and game_id in match_info_dict:
        match_info = match_info_dict[game_id]
        season_id = match_info['season_id']
        competition_id = match_info['competition_id']
        game_day = match_info['game_day']
        venue = match_info['venue']
    else:
        season_id = 0
        competition_id = 0
        game_day = 0
        venue = "unknown"
    
    # 정규화된 좌표 준비
    sx = df["start_x"].values / 105.0
    sy = df["start_y"].values / 68.0
    ex = df["end_x"].values / 105.0
    ey = df["end_y"].values / 68.0
    
    # 마지막 이벤트의 end_x, end_y는 예측해야 하므로 0으로 설정 (마스킹)
    ex[-1] = 0.0
    ey[-1] = 0.0
    
    # 시간 정규화 (에피소드 내 상대 시간)
    time_seconds = df["time_seconds"].values
    if len(time_seconds) > 1:
        time_norm = (time_seconds - time_seconds[0]) / (time_seconds[-1] - time_seconds[0] + 1e-8)
    else:
        time_norm = np.array([0.0])
    
    # Categorical features (embedding 사용)
    team_ids = df["team_id"].values
    player_ids = df["player_id"].values
    type_names = df["type_name"].values
    result_names = df["result_name"].fillna("").values
    is_home = df["is_home"].astype(int).values
    period_ids = df["period_id"].values  # 전반=1, 후반=2
    
    # type_name과 result_name 합치기 (예: "Pass_Successful")
    type_result_combined = [f"{type_name}_{result_name}" if result_name else type_name 
                           for type_name, result_name in zip(type_names, result_names)]
    
    # 위치 기반 feature 계산 (정규화 전 좌표 사용)
    raw_sx = df["start_x"].values
    raw_sy = df["start_y"].values
    
    # 공격 방향 결정: 홈팀 전반은 오른쪽(105)이 공격, 후반은 반대
    attacking_right = ((is_home == 1) & (period_ids == 1)) | ((is_home == 0) & (period_ids == 2))
    
    # 공격 진영 여부 (attacking half)
    is_attacking_half = np.where(attacking_right, raw_sx > 52.5, raw_sx < 52.5).astype(float)
    
    # 페널티 에어리어 정의 (FIFA 규격)
    penalty_y_min, penalty_y_max = 13.84, 54.16
    
    # 왼쪽 페널티 에어리어: x < 16.5
    in_left_penalty = (raw_sx < 16.5) & (raw_sy > penalty_y_min) & (raw_sy < penalty_y_max)
    # 오른쪽 페널티 에어리어: x > 88.5
    in_right_penalty = (raw_sx > 88.5) & (raw_sy > penalty_y_min) & (raw_sy < penalty_y_max)
    
    # 공격 페널티 에어리어 여부
    is_attacking_penalty = np.where(attacking_right, in_right_penalty, in_left_penalty).astype(float)
    # 수비 페널티 에어리어 여부
    is_defensive_penalty = np.where(attacking_right, in_left_penalty, in_right_penalty).astype(float)
    
    # 구역 구분 (3x3 그리드)
    raw_zone_x = np.digitize(raw_sx, bins=[35, 70])
    zone_x = np.where(attacking_right, raw_zone_x, 2 - raw_zone_x)
    zone_y = np.digitize(raw_sy, bins=[22.67, 45.33])
    
    # ========== 새로운 피처 엔지니어링 ==========
    # 골 위치 (공격 방향에 따라)
    goal_x = np.where(attacking_right, 105.0, 0.0)
    goal_y = 34.0  # 골대 중앙
    
    # 현재 위치에서 골까지의 거리와 각도
    dist_to_goal = np.sqrt((raw_sx - goal_x)**2 + (raw_sy - goal_y)**2) / 105.0  # 정규화
    angle_to_goal = np.arctan2(goal_y - raw_sy, goal_x - raw_sx) / np.pi  # [-1, 1]
    
    # 이전 이벤트의 end와 현재 이벤트의 start 차이 (연속성)
    raw_ex = df["end_x"].values
    raw_ey = df["end_y"].values
    prev_end_to_curr_start_x = np.zeros(len(df))
    prev_end_to_curr_start_y = np.zeros(len(df))
    prev_end_to_curr_start_x[1:] = (raw_sx[1:] - raw_ex[:-1]) / 105.0
    prev_end_to_curr_start_y[1:] = (raw_sy[1:] - raw_ey[:-1]) / 68.0
    
    # 이전 이벤트와 같은 팀인지
    same_team_as_prev = np.zeros(len(df))
    same_team_as_prev[1:] = (team_ids[1:] == team_ids[:-1]).astype(float)
    
    # 에피소드 내 누적 x 이동량 (공격 방향 기준)
    cumulative_x = np.zeros(len(df))
    for i in range(1, len(df)):
        movement = raw_ex[i-1] - raw_sx[i-1]
        if not attacking_right[i-1]:
            movement = -movement
        cumulative_x[i] = cumulative_x[i-1] + movement
    cumulative_x = cumulative_x / 105.0  # 정규화
    
    # 에피소드 내 현재 이벤트 위치 비율 (0~1)
    n_events = len(df)
    event_idx_ratio = np.arange(n_events) / max(n_events - 1, 1)
    
    # ========== 추가 피처 엔지니어링 ==========
    
    # 1. 골대 양 포스트 사이 각도 (슈팅 앵글) - 슛 위치의 질
    goal_post_left = 34.0 - 3.66
    goal_post_right = 34.0 + 3.66
    angle_to_left_post = np.arctan2(goal_post_left - raw_sy, goal_x - raw_sx)
    angle_to_right_post = np.arctan2(goal_post_right - raw_sy, goal_x - raw_sx)
    shooting_angle = np.abs(angle_to_right_post - angle_to_left_post) / np.pi  # [0, 1]
    
    # 2. 중앙 vs 측면 (필드 중앙 1/3 영역인지)
    is_central = ((raw_sy > 22.67) & (raw_sy < 45.33)).astype(float)
    
    # 3. 6야드 박스 (골 에어리어) 여부
    in_left_6yard = (raw_sx < 5.5) & (raw_sy > 28.5) & (raw_sy < 39.5)
    in_right_6yard = (raw_sx > 99.5) & (raw_sy > 28.5) & (raw_sy < 39.5)
    is_attacking_6yard = np.where(attacking_right, in_right_6yard, in_left_6yard).astype(float)
    
    # 4. 같은 팀 연속 이벤트 수 (점유 길이)
    possession_length = np.zeros(len(df))
    for i in range(len(df)):
        if i == 0:
            possession_length[i] = 1
        elif team_ids[i] == team_ids[i-1]:
            possession_length[i] = possession_length[i-1] + 1
        else:
            possession_length[i] = 1
    possession_length = possession_length / 20.0  # 정규화
    
    # 5. 이전 3개 이벤트의 평균 위치
    avg_prev_x = np.zeros(len(df))
    avg_prev_y = np.zeros(len(df))
    for i in range(len(df)):
        if i >= 3:
            avg_prev_x[i] = np.mean(raw_sx[i-3:i]) / 105.0
            avg_prev_y[i] = np.mean(raw_sy[i-3:i]) / 68.0
        elif i > 0:
            avg_prev_x[i] = np.mean(raw_sx[:i]) / 105.0
            avg_prev_y[i] = np.mean(raw_sy[:i]) / 68.0
        else:
            avg_prev_x[i] = raw_sx[i] / 105.0
            avg_prev_y[i] = raw_sy[i] / 68.0
    
    # 6. 현재 위치와 이전 평균 위치의 차이 (이동 경향)
    curr_vs_avg_x = sx - avg_prev_x
    curr_vs_avg_y = sy - avg_prev_y
    
    # 7. 골대 정면 여부 (골대 y 범위 내에 있는지)
    is_goal_front = ((raw_sy > goal_post_left) & (raw_sy < goal_post_right)).astype(float)
    
    numerical_features = []
    
    # Pre-calculate distances and angles for all events
    # Note: ex[-1] is 0.0, so distances[-1] is invalid, but we only use distances[i-1]
    # So for i=last, we use distances[last-1], which is valid.
    dxs = ex - sx
    dys = ey - sy
    distances = np.sqrt(dxs**2 + dys**2)
    angles = np.arctan2(dys, dxs) / np.pi  # [-1, 1]
    
    # dt 계산 (이전 이벤트와의 시간 차이)
    dt = np.zeros(len(df))
    if len(time_seconds) > 1:
        dt[1:] = time_seconds[1:] - time_seconds[:-1]
        dt = dt / (np.max(dt) + 1e-8)  # 정규화 (0~1 범위)
    
    # 8. 이전 이벤트들의 이동 방향 일관성 (최근 3개)
    direction_consistency = np.zeros(len(df))
    for i in range(3, len(df)):
        prev_angles = angles[i-3:i]
        if len(prev_angles) > 1:
            direction_consistency[i] = 1.0 - min(np.std(prev_angles), 1.0)
    
    for i in range(len(df)):
        # Previous event features
        if i > 0:
            prev_dist = distances[i-1]
            prev_angle = angles[i-1]
            prev_dx = dxs[i-1]  # 이전 이벤트의 x 방향 이동량
            prev_dy = dys[i-1]  # 이전 이벤트의 y 방향 이동량
            # 속도 계산 (거리 / 시간), dt가 0이면 0으로 처리
            prev_speed = prev_dist / (dt[i] + 1e-8) if dt[i] > 0 else 0.0
            curr_dt = dt[i]  # 현재 이벤트와 이전 이벤트의 시간 차이
        else:
            prev_dist = 0.0
            prev_angle = 0.0
            prev_dx = 0.0
            prev_dy = 0.0
            prev_speed = 0.0
            curr_dt = 0.0
        
        # 현재 이벤트의 입력 (총 31개 numerical features)
        feat = [
            sx[i], sy[i],  # 현재 이벤트의 start 좌표
            ex[i], ey[i],  # 현재 이벤트의 end_x, end_y (마지막은 0으로 마스킹됨)
            time_norm[i],  # 정규화된 시간
            curr_dt,  # 이전 이벤트와의 시간 차이 (정규화)
            prev_dist,  # 이전 이벤트의 이동 거리
            prev_angle,  # 이전 이벤트의 이동 각도
            prev_dx,  # 이전 이벤트의 x 방향 이동량
            prev_dy,  # 이전 이벤트의 y 방향 이동량
            prev_speed,  # 이전 이벤트의 속도
            is_attacking_half[i],  # 공격 진영 여부
            is_attacking_penalty[i],  # 공격 페널티 에어리어 여부
            is_defensive_penalty[i],  # 수비 페널티 에어리어 여부
            # 기존 피처들
            dist_to_goal[i],  # 골까지의 거리
            angle_to_goal[i],  # 골까지의 각도
            prev_end_to_curr_start_x[i],  # 이전 end와 현재 start의 x 차이
            prev_end_to_curr_start_y[i],  # 이전 end와 현재 start의 y 차이
            same_team_as_prev[i],  # 이전 이벤트와 같은 팀인지
            cumulative_x[i],  # 누적 x 이동량
            event_idx_ratio[i],  # 에피소드 내 이벤트 위치
            # 새로운 피처들 (10개 추가)
            shooting_angle[i],  # 골대 양 포스트 사이 각도
            is_central[i],  # 중앙 영역 여부
            is_attacking_6yard[i],  # 공격 6야드 박스 여부
            possession_length[i],  # 같은 팀 연속 이벤트 수
            avg_prev_x[i],  # 이전 3개 이벤트 평균 x
            avg_prev_y[i],  # 이전 3개 이벤트 평균 y
            curr_vs_avg_x[i],  # 현재 vs 평균 x 차이
            curr_vs_avg_y[i],  # 현재 vs 평균 y 차이
            is_goal_front[i],  # 골대 정면 여부
            direction_consistency[i],  # 이동 방향 일관성
        ]
        numerical_features.append(feat)
    
    # Vocab 정보를 사용하여 인덱스 변환
    type_result_to_idx = vocab_info['type_result_to_idx']
    team_id_to_idx = vocab_info['team_id_to_idx']
    player_id_to_idx = vocab_info['player_id_to_idx']
    season_id_to_idx = vocab_info['season_id_to_idx']
    competition_id_to_idx = vocab_info['competition_id_to_idx']
    venue_to_idx = vocab_info['venue_to_idx']
    max_game_day = vocab_info['max_game_day']
    
    type_result_indices = [type_result_to_idx.get(name, 0) for name in type_result_combined]
    team_indices = [team_id_to_idx.get(tid, 0) for tid in team_ids]
    player_indices = [player_id_to_idx.get(pid, 0) for pid in player_ids]
    is_home_indices = is_home.tolist()
    
    # match_info features를 인덱스로 변환
    season_idx = season_id_to_idx.get(season_id, 0)
    competition_idx = competition_id_to_idx.get(competition_id, 0)
    venue_idx = venue_to_idx.get(venue, 0)
    game_day_norm = game_day / max(max_game_day, 1)
    
    return {
        'numerical_features': np.array(numerical_features, dtype="float32"),  # [N_events, 21]
        'type_result_indices': np.array(type_result_indices, dtype="int64"),
        'team_indices': np.array(team_indices, dtype="int64"),
        'player_indices': np.array(player_indices, dtype="int64"),
        'is_home_indices': np.array(is_home_indices, dtype="int64"),
        'period_indices': np.array(period_ids - 1, dtype="int64"),  # 전반=0, 후반=1
        'zone_x_indices': np.array(zone_x, dtype="int64"),
        'zone_y_indices': np.array(zone_y, dtype="int64"),
        'game_episode': df['game_episode'].iloc[0],  # 에피소드 이름 저장
        # match_info features
        'season_idx': season_idx,
        'competition_idx': competition_idx,
        'venue_idx': venue_idx,
        'game_day_norm': game_day_norm,
    }


def load_all_test_episodes(test_dir, vocab_info, match_info_dict=None):
    """모든 테스트 에피소드 파일을 로드"""
    episodes = []
    episode_paths = []
    
    # 모든 CSV 파일 찾기
    pattern = os.path.join(test_dir, "*", "*.csv")
    all_files = sorted(glob.glob(pattern))
    
    print(f"총 {len(all_files)}개의 테스트 에피소드 파일 발견")
    
    # 테스트 에피소드 로드
    for filepath in tqdm(all_files, desc="테스트 에피소드 로드 중"):
        data = load_test_episode_sequence(filepath, vocab_info, match_info_dict)
        if data is not None and len(data['numerical_features']) > 0:
            episodes.append(data)
            episode_paths.append(filepath)
    
    print(f"로드된 테스트 에피소드 수: {len(episodes)}")
    
    return episodes, episode_paths


class TestEpisodeDataset(Dataset):
    """테스트 에피소드 데이터셋"""
    def __init__(self, episodes, max_seq_len=512):
        self.episodes = episodes
        self.max_seq_len = max_seq_len
    
    def __len__(self):
        return len(self.episodes)
    
    def __getitem__(self, idx):
        episode_data = self.episodes[idx]
        
        numerical_features = episode_data['numerical_features']  # [N_events, 21]
        type_result_indices = episode_data['type_result_indices']  # [N_events]
        team_indices = episode_data['team_indices']  # [N_events]
        player_indices = episode_data['player_indices']  # [N_events]
        is_home_indices = episode_data['is_home_indices']  # [N_events]
        period_indices = episode_data['period_indices']  # [N_events]
        zone_x_indices = episode_data['zone_x_indices']  # [N_events]
        zone_y_indices = episode_data['zone_y_indices']  # [N_events]
        game_episode = episode_data['game_episode']
        
        # match_info features
        season_idx = episode_data['season_idx']
        competition_idx = episode_data['competition_idx']
        venue_idx = episode_data['venue_idx']
        game_day_norm = episode_data['game_day_norm']
        
        # 시퀀스 길이 제한
        seq_len = min(len(numerical_features), self.max_seq_len)
        numerical_features = numerical_features[:seq_len]
        type_result_indices = type_result_indices[:seq_len]
        team_indices = team_indices[:seq_len]
        player_indices = player_indices[:seq_len]
        is_home_indices = is_home_indices[:seq_len]
        period_indices = period_indices[:seq_len]
        zone_x_indices = zone_x_indices[:seq_len]
        zone_y_indices = zone_y_indices[:seq_len]
        
        return {
            'numerical_features': torch.tensor(numerical_features, dtype=torch.float32),  # [N_events, 21]
            'type_result_indices': torch.tensor(type_result_indices, dtype=torch.long),  # [N_events]
            'team_indices': torch.tensor(team_indices, dtype=torch.long),  # [N_events]
            'player_indices': torch.tensor(player_indices, dtype=torch.long),  # [N_events]
            'is_home_indices': torch.tensor(is_home_indices, dtype=torch.long),  # [N_events]
            'period_indices': torch.tensor(period_indices, dtype=torch.long),  # [N_events]
            'zone_x_indices': torch.tensor(zone_x_indices, dtype=torch.long),  # [N_events]
            'zone_y_indices': torch.tensor(zone_y_indices, dtype=torch.long),  # [N_events]
            'length': seq_len,
            'game_episode': game_episode,
            # match_info features
            'season_idx': torch.tensor(season_idx, dtype=torch.long),
            'competition_idx': torch.tensor(competition_idx, dtype=torch.long),
            'venue_idx': torch.tensor(venue_idx, dtype=torch.long),
            'game_day_norm': torch.tensor(game_day_norm, dtype=torch.float32),
        }


def predict(model, dataloader, device):
    """모든 테스트 에피소드에 대해 마지막 이벤트의 end_x, end_y 예측
    Returns:
        predictions: np.array of shape [N_episodes, 2] (end_x, end_y)
        game_episodes: list of game_episode strings
    """
    model.eval()
    predictions = []  # [[end_x, end_y], ...]
    game_episodes = []  # [game_episode, ...]
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="예측 중"):
            numerical_features = batch['numerical_features'].to(device)  # [B, T, 21]
            type_result_indices = batch['type_result_indices'].to(device)  # [B, T]
            team_indices = batch['team_indices'].to(device)  # [B, T]
            player_indices = batch['player_indices'].to(device)  # [B, T]
            is_home_indices = batch['is_home_indices'].to(device)  # [B, T]
            period_indices = batch['period_indices'].to(device)  # [B, T]
            zone_x_indices = batch['zone_x_indices'].to(device)  # [B, T]
            zone_y_indices = batch['zone_y_indices'].to(device)  # [B, T]
            lengths = batch['lengths'].to(device)
            batch_game_episodes = batch['game_episode']  # list of strings
            # match_info features
            season_indices = batch['season_indices'].to(device)  # [B]
            competition_indices = batch['competition_indices'].to(device)  # [B]
            venue_indices = batch['venue_indices'].to(device)  # [B]
            game_day_norms = batch['game_day_norms'].to(device)  # [B]
            
            # Forward - 마지막 이벤트의 end_x, end_y 예측
            outputs = model(
                numerical_features, 
                type_result_indices, 
                team_indices, 
                player_indices, 
                is_home_indices,
                period_indices,
                zone_x_indices,
                zone_y_indices,
                season_indices,
                competition_indices,
                venue_indices,
                game_day_norms,
                lengths, 
                mask_current_end=True
            )  # [B, T, 2]
            
            for b in range(numerical_features.size(0)):
                seq_len = lengths[b].item()
                if seq_len > 0:
                    # 마지막 이벤트의 end_x, end_y 예측
                    last_pred = outputs[b, seq_len - 1]  # [2] 마지막 이벤트의 end_x, end_y 예측
                    
                    # 정규화 해제
                    last_pred_denorm = last_pred.cpu().numpy() * np.array([105.0, 68.0])
                    
                    # 예측값 클리핑 (필드 범위 내로)
                    end_x = np.clip(last_pred_denorm[0], 0.0, 105.0)
                    end_y = np.clip(last_pred_denorm[1], 0.0, 68.0)
                    
                    predictions.append([end_x, end_y])
                    game_episodes.append(batch_game_episodes[b])
    
    return np.array(predictions), game_episodes


def main():
    # 1. Vocab 정보 로드 (저장된 파일이 있으면 사용, 없으면 수집)
    print("=" * 50)
    print("Vocab 정보 로드 중...")
    vocab_info = load_vocab_info("vocab_info.json")
    
    if vocab_info is None:
        print("저장된 Vocab 정보가 없습니다. Train 데이터에서 수집합니다...")
        _, _, vocab_info = load_all_episodes(TRAIN_DIR)
    else:
        print("저장된 Vocab 정보를 사용합니다.")
    
    # 2. Match info 로드
    print("=" * 50)
    print("Match info 로드 중...")
    match_info_dict = load_match_info(MATCH_INFO_PATH)
    print(f"총 {len(match_info_dict)}개의 경기 정보 로드 완료")
    
    # 3. Test 데이터 로드
    print("=" * 50)
    print("Test 데이터 로드 중...")
    test_episodes, test_episode_paths = load_all_test_episodes(TEST_DIR, vocab_info, match_info_dict)
    
    # 3. Dataset & DataLoader
    test_dataset = TestEpisodeDataset(test_episodes, max_seq_len=MAX_SEQ_LEN)
    
    # collate_fn 수정 (game_episode 및 match_info 포함)
    def test_collate_fn(batch):
        numerical_features_list = [item['numerical_features'] for item in batch]
        type_result_indices_list = [item['type_result_indices'] for item in batch]
        team_indices_list = [item['team_indices'] for item in batch]
        player_indices_list = [item['player_indices'] for item in batch]
        is_home_indices_list = [item['is_home_indices'] for item in batch]
        period_indices_list = [item['period_indices'] for item in batch]
        zone_x_indices_list = [item['zone_x_indices'] for item in batch]
        zone_y_indices_list = [item['zone_y_indices'] for item in batch]
        lengths = torch.tensor([item['length'] for item in batch], dtype=torch.long)
        game_episodes = [item['game_episode'] for item in batch]
        
        # match_info features
        season_indices = torch.stack([item['season_idx'] for item in batch])  # [B]
        competition_indices = torch.stack([item['competition_idx'] for item in batch])  # [B]
        venue_indices = torch.stack([item['venue_idx'] for item in batch])  # [B]
        game_day_norms = torch.stack([item['game_day_norm'] for item in batch])  # [B]
        
        # 시퀀스 패딩
        padded_numerical_features = pad_sequence(numerical_features_list, batch_first=True)  # [B, T, 21]
        padded_type_result_indices = pad_sequence(type_result_indices_list, batch_first=True, padding_value=0)  # [B, T]
        padded_team_indices = pad_sequence(team_indices_list, batch_first=True, padding_value=0)  # [B, T]
        padded_player_indices = pad_sequence(player_indices_list, batch_first=True, padding_value=0)  # [B, T]
        padded_is_home_indices = pad_sequence(is_home_indices_list, batch_first=True, padding_value=0)  # [B, T]
        padded_period_indices = pad_sequence(period_indices_list, batch_first=True, padding_value=0)  # [B, T]
        padded_zone_x_indices = pad_sequence(zone_x_indices_list, batch_first=True, padding_value=0)  # [B, T]
        padded_zone_y_indices = pad_sequence(zone_y_indices_list, batch_first=True, padding_value=0)  # [B, T]
        
        return {
            'numerical_features': padded_numerical_features,
            'type_result_indices': padded_type_result_indices,
            'team_indices': padded_team_indices,
            'player_indices': padded_player_indices,
            'is_home_indices': padded_is_home_indices,
            'period_indices': padded_period_indices,
            'zone_x_indices': padded_zone_x_indices,
            'zone_y_indices': padded_zone_y_indices,
            'lengths': lengths,
            'game_episode': game_episodes,
            # match_info features
            'season_indices': season_indices,
            'competition_indices': competition_indices,
            'venue_indices': venue_indices,
            'game_day_norms': game_day_norms,
        }
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=test_collate_fn,
        num_workers=0
    )
    
    # 4. 5개 Fold 모델 로드 및 예측
    print("=" * 50)
    print("5개 Fold 모델 로드 및 예측 중...")
    
    all_predictions = []  # 각 fold의 예측값 저장
    
    for fold in range(1, N_FOLDS + 1):
        model_path = f"transformer_decoder_fold{fold}.pth"
        
        if not os.path.exists(model_path):
            print(f"경고: {model_path} 파일을 찾을 수 없습니다. 건너뜁니다.")
            continue
        
        print(f"\nFold {fold} 모델 로드 중...")
        model = TransformerDecoderModel(
            d_model=D_MODEL,
            nhead=NHEAD,
            num_layers=NUM_LAYERS,
            dim_feedforward=DIM_FEEDFORWARD,
            dropout=DROPOUT,
            max_seq_len=MAX_SEQ_LEN,
            num_type_result=vocab_info['num_type_result'],
            num_team_ids=vocab_info['num_team_ids'],
            num_player_ids=vocab_info['num_player_ids'],
            num_season_ids=vocab_info['num_season_ids'],
            num_competition_ids=vocab_info['num_competition_ids'],
            num_venues=vocab_info['num_venues']
        ).to(DEVICE)
        
        # 학습된 가중치 로드
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        print(f"Fold {fold} 모델 로드 완료: {model_path}")
        
        # 예측
        fold_predictions, game_episodes = predict(model, test_loader, DEVICE)
        all_predictions.append(fold_predictions)
        print(f"Fold {fold} 예측 완료")
    
    if len(all_predictions) == 0:
        raise FileNotFoundError("모든 fold 모델 파일을 찾을 수 없습니다.")
    
    # 5. 예측값 평균 계산
    print("=" * 50)
    print(f"{len(all_predictions)}개 모델의 예측값 평균 계산 중...")
    all_predictions = np.array(all_predictions)  # [N_folds, N_episodes, 2]
    mean_predictions = np.mean(all_predictions, axis=0)  # [N_episodes, 2]
    
    # 6. 결과 저장
    print("=" * 50)
    print("결과 저장 중...")
    results_df = pd.DataFrame({
        'game_episode': game_episodes,
        'end_x': mean_predictions[:, 0],
        'end_y': mean_predictions[:, 1]
    })
    
    # sample_submission.csv와 동일한 순서로 정렬 (game_episode 기준)
    sample_submission = pd.read_csv("./data/sample_submission.csv")
    results_df = results_df.set_index('game_episode')
    sample_submission = sample_submission.set_index('game_episode')
    
    # sample_submission의 순서대로 정렬
    results_df = results_df.reindex(sample_submission.index)
    
    # 결과 저장
    results_df = results_df.reset_index()
    results_df.to_csv("submit.csv", index=False)
    
    print(f"예측 완료! 총 {len(results_df)}개의 예측 결과 저장됨")
    print("저장 위치: submit.csv")
    print("\n=== 샘플 결과 ===")
    print(results_df.head(10))


if __name__ == "__main__":
    main()

