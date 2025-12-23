import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from tqdm import tqdm
import os
import glob
import json
import random

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

# 하이퍼파라미터
SEED = 42
TRAIN_DIR = "./data/train"
MATCH_INFO_PATH = "./data/match_info.csv"
GLOBAL_STATS_PATH = "./data/global_stats.json"
BATCH_SIZE = 128
EPOCHS = 200
LR = 3e-5  # 학습률 조정 (안정성과 속도 균형)
D_MODEL = 384  # 256 -> 384로 증가
NHEAD = 8
NUM_LAYERS = 6  # 4 -> 6으로 증가
DIM_FEEDFORWARD = 768  # 512 -> 768로 증가
DROPOUT = 0.1
MASK_PROB = 0.15  # 마스킹 확률
MAX_SEQ_LEN = 512
WARMUP_EPOCHS = 5  # Learning rate warmup
GRAD_CLIP = 0.5  # Gradient clipping (적절한 수준)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", DEVICE)


def set_seed(seed):
    """재현성을 위한 시드 고정"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # multi-GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"Seed 고정: {seed}")


def load_match_info(match_info_path):
    """
    match_info.csv를 로드하여 game_id -> match_info 딕셔너리 생성
    """
    df = pd.read_csv(match_info_path)
    match_info_dict = {}
    for _, row in df.iterrows():
        game_id = row['game_id']
        match_info_dict[game_id] = {
            'season_id': row['season_id'],
            'competition_id': row['competition_id'],
            'game_day': row['game_day'],
            'venue': row['venue']
        }
    return match_info_dict


def load_global_stats(global_stats_path):
    """
    전역 통계 파일을 로드합니다.
    """
    if os.path.exists(global_stats_path):
        with open(global_stats_path, 'r') as f:
            return json.load(f)
    return None


def get_player_stats_features(player_id, game_stats):
    """선수 통계 피처를 반환합니다.
    
    Args:
        player_id: 선수 ID
        game_stats: 해당 경기에서 사용할 수 있는 통계 (해당 경기 이전까지의 누적)
    """
    default = [0.5, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0]
    
    if game_stats is None:
        return default
    
    player_stats = game_stats.get('player_stats', {})
    stats = player_stats.get(str(player_id), None)
    
    if stats is None:
        return default
    
    return [
        stats.get('pass_success_rate', 0.5),
        stats.get('avg_pass_distance', 0.0),
        stats.get('shot_count', 0.0),
        stats.get('avg_start_x', 0.5),
        stats.get('avg_start_y', 0.5),
        stats.get('defensive_ratio', 0.0),
        stats.get('avg_carry_distance', 0.0),
        stats.get('action_entropy', 0.0),
    ]


def get_team_stats_features(team_id, game_stats):
    """팀 통계 피처를 반환합니다.
    
    Args:
        team_id: 팀 ID
        game_stats: 해당 경기에서 사용할 수 있는 통계 (해당 경기 이전까지의 누적)
    """
    default = [0.5, 0.0, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0]
    
    if game_stats is None:
        return default
    
    team_stats = game_stats.get('team_stats', {})
    stats = team_stats.get(str(team_id), None)
    
    if stats is None:
        return default
    
    return [
        stats.get('pass_success_rate', 0.5),
        stats.get('avg_pass_distance', 0.0),
        stats.get('avg_x', 0.5),
        stats.get('avg_y', 0.5),
        stats.get('offensive_ratio', 0.5),
        stats.get('defensive_ratio', 0.0),
        stats.get('shots_per_100_events', 0.0),
        0.0,  # 예비 슬롯
    ]


def get_action_stats_features(type_name, game_stats):
    """액션 타입 통계 피처를 반환합니다.
    
    Args:
        type_name: 액션 타입 이름
        game_stats: 해당 경기에서 사용할 수 있는 통계 (해당 경기 이전까지의 누적)
    """
    default = [0.0, 0.5, 0.0]
    
    if game_stats is None:
        return default
    
    action_stats = game_stats.get('action_stats', {})
    stats = action_stats.get(type_name, None)
    
    if stats is None:
        return default
    
    return [
        stats.get('avg_distance', 0.0),
        stats.get('success_rate', 0.5),
        stats.get('frequency', 0.0),
    ]


def get_zone_stats_features(start_x, start_y, game_stats):
    """위치 구역 통계 피처를 반환합니다.
    
    Args:
        start_x, start_y: 시작 좌표
        game_stats: 해당 경기에서 사용할 수 있는 통계 (해당 경기 이전까지의 누적)
    """
    default = [0.5, 0.0, 0.0]
    
    if game_stats is None:
        return default
    
    # 그리드 좌표 계산 (5x3)
    if start_x <= 21:
        gx = 0
    elif start_x <= 42:
        gx = 1
    elif start_x <= 63:
        gx = 2
    elif start_x <= 84:
        gx = 3
    else:
        gx = 4
    
    if start_y <= 22.67:
        gy = 0
    elif start_y <= 45.33:
        gy = 1
    else:
        gy = 2
    
    zone_stats = game_stats.get('zone_stats', {})
    key = f"{gx}_{gy}"
    stats = zone_stats.get(key, None)
    
    if stats is None:
        return default
    
    return [
        stats.get('pass_success_rate', 0.5),
        stats.get('shot_success_rate', 0.0),
        stats.get('event_density', 0.0),
    ]


def get_game_stats_features(game_id, team_id, game_stats, match_info_dict):
    """경기 통계 피처를 반환합니다.
    
    이 함수는 현재 경기 결과를 사용하지 않고 기본값만 반환합니다.
    (경기 결과는 미래 정보이므로 Data Leakage 방지)
    """
    # 경기 결과는 Data Leakage이므로 사용하지 않음
    return [0.0, 0.0, 0.0]


def get_game_cumulative_stats(game_id, global_stats):
    """해당 경기에서 사용할 수 있는 통계를 반환합니다.
    
    이 통계는 해당 경기 "이전까지의" 누적 데이터만 포함합니다.
    """
    if global_stats is None:
        return None
    
    game_cumulative = global_stats.get('game_cumulative_stats', {})
    return game_cumulative.get(str(game_id), None)


def get_ingame_stats_features(game_id, game_episode, event_idx, player_id, team_id, global_stats):
    """에피소드/경기/시즌 통계 피처를 반환합니다.
    
    Args:
        game_id: 경기 ID (예: 126283)
        game_episode: game_episode (예: "126283_1")
        event_idx: 에피소드 내 이벤트 인덱스 (0부터 시작)
        player_id: 선수 ID
        team_id: 팀 ID
        global_stats: 전역 통계
    
    Returns:
        [에피소드 통계 5개, 경기 통계 5개, 시즌 통계 5개] = 총 15개
    """
    default_episode = [0.0, 0.5, 0.0, 0.5, 0.0]
    default_game = [0.0, 0.5, 0.0, 0.5, 0.0]
    default_season = [0.0, 0.5, 0.0, 0.5, 0.0]
    
    if global_stats is None:
        return default_episode + default_game + default_season
    
    # 1. 에피소드 통계 (에피소드 내에서만)
    episode_stats_dict = global_stats.get('episode_stats', {})
    episode_stats_list = episode_stats_dict.get(str(game_episode), None)
    
    if episode_stats_list is None or event_idx >= len(episode_stats_list):
        episode_feats = default_episode
    else:
        ep_stats = episode_stats_list[event_idx]
        episode_feats = [
            ep_stats.get('player_episode_events', 0.0),
            ep_stats.get('player_episode_pass_success', 0.5),
            ep_stats.get('player_episode_shots', 0.0),
            ep_stats.get('team_episode_possession', 0.5),
            ep_stats.get('team_episode_shots', 0.0),
        ]
    
    # 2. 경기 통계 (경기 전체에서 누적)
    game_stats_list = global_stats.get('game_stats', {}).get(str(game_id), None)
    
    if game_stats_list is None:
        game_feats = default_game
    else:
        # 경기 내에서 해당 이벤트를 찾기
        game_event = None
        for event in game_stats_list:
            if event['game_episode'] == game_episode and event['event_idx_in_episode'] == event_idx:
                game_event = event
                break
        
        if game_event is None:
            game_feats = default_game
        else:
            game_feats = [
                game_event.get('player_game_events', 0.0),
                game_event.get('player_game_pass_success', 0.5),
                game_event.get('player_game_shots', 0.0),
                game_event.get('team_game_possession', 0.5),
                game_event.get('team_game_shots', 0.0),
            ]
    
    # 3. 시즌 통계 (경기 이전까지의 누적)
    game_cumulative = get_game_cumulative_stats(game_id, global_stats)
    player_feats_season = get_player_stats_features(player_id, game_cumulative)
    team_feats_season = get_team_stats_features(team_id, game_cumulative)
    
    # 시즌 통계는 선수/팀 통계에서 일부만 사용 (5개로 맞춤)
    season_feats = [
        player_feats_season[0],  # pass_success_rate
        player_feats_season[2],  # shot_count
        team_feats_season[0],  # pass_success_rate
        team_feats_season[4],  # offensive_ratio
        team_feats_season[6],  # shots_per_100_events
    ]
    
    return episode_feats + game_feats + season_feats


def load_episode_sequence(filepath, match_info_dict=None, global_stats=None):
    """
    에피소드 CSV 파일을 읽어서 각 이벤트 단위로 변환
    각 이벤트에서 이전 이벤트들의 정보를 보고 현재 이벤트의 end_x, end_y를 예측
    
    Returns:
        dict with features for each event and target end_x, end_y
    """
    df = pd.read_csv(filepath)
    df = df.sort_values("time_seconds").reset_index(drop=True)
    
    if len(df) < 2:
        return None
    
    # 파일 경로에서 game_id 추출 (예: data/train/126283/126283_1.csv -> 126283)
    game_id = int(os.path.basename(os.path.dirname(filepath)))
    
    # game_episode 추출 (예: "126283_1")
    game_episode = df['game_episode'].iloc[0] if 'game_episode' in df.columns else None
    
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
    
    # 시간 정규화 (에피소드 내 상대 시간)
    time_seconds = df["time_seconds"].values
    time_norm = (time_seconds - time_seconds[0]) / (time_seconds[-1] - time_seconds[0] + 1e-8)
    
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
    # is_home=True, period=1 -> 오른쪽 공격 (attacking_right=True)
    # is_home=True, period=2 -> 왼쪽 공격 (attacking_right=False)
    # is_home=False -> 홈팀의 반대
    attacking_right = ((is_home == 1) & (period_ids == 1)) | ((is_home == 0) & (period_ids == 2))
    
    # 공격 진영 여부 (attacking half)
    # attacking_right=True: x > 52.5이면 공격 진영
    # attacking_right=False: x < 52.5이면 공격 진영
    is_attacking_half = np.where(attacking_right, raw_sx > 52.5, raw_sx < 52.5).astype(float)
    
    # 페널티 에어리어 정의 (FIFA 규격)
    # 골라인에서 16.5m, 중앙에서 좌우 20.15m (y: 13.84 ~ 54.16)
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
    # x 방향: 0=수비(0~35), 1=중앙(35~70), 2=공격(70~105) - 공격 방향 기준으로 조정
    raw_zone_x = np.digitize(raw_sx, bins=[35, 70])  # 0, 1, 2
    # 공격 방향이 왼쪽이면 뒤집기 (0->2, 2->0)
    zone_x = np.where(attacking_right, raw_zone_x, 2 - raw_zone_x)
    
    # y 방향: 0=왼쪽(0~22.67), 1=중앙(22.67~45.33), 2=오른쪽(45.33~68)
    zone_y = np.digitize(raw_sy, bins=[22.67, 45.33])  # 0, 1, 2
    
    # ========== 새로운 피처 엔지니어링 ==========
    # 골 위치 (공격 방향에 따라)
    # attacking_right=True: 공격 골대는 (105, 34)
    # attacking_right=False: 공격 골대는 (0, 34)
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
        # 공격 방향이 오른쪽이면 양수가 공격 진행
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
    # 골대 포스트: y = 34 ± 3.66m (7.32m 골대)
    goal_post_left = 34.0 - 3.66
    goal_post_right = 34.0 + 3.66
    angle_to_left_post = np.arctan2(goal_post_left - raw_sy, goal_x - raw_sx)
    angle_to_right_post = np.arctan2(goal_post_right - raw_sy, goal_x - raw_sx)
    shooting_angle = np.abs(angle_to_right_post - angle_to_left_post) / np.pi  # [0, 1]
    
    # 2. 중앙 vs 측면 (필드 중앙 1/3 영역인지)
    is_central = ((raw_sy > 22.67) & (raw_sy < 45.33)).astype(float)
    
    # 3. 6야드 박스 (골 에어리어) 여부
    # 골라인에서 5.5m, 골대에서 좌우 5.5m (y: 28.5 ~ 39.5)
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
    possession_length = possession_length / 20.0  # 정규화 (보통 20개 이상 연속은 드묾)
    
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
    
    # 각 이벤트마다: 
    # - 이전 이벤트들의 모든 정보 (start_x, start_y, end_x, end_y 포함) - attention으로 볼 수 있음
    # - 현재 이벤트의 정보 (start_x, start_y, 그리고 다른 feature들) - 단, end_x, end_y만 제외
    # 타겟: 현재 이벤트의 end_x, end_y
    # Causal masking으로 각 위치에서 이전 정보 + 현재 위치의 end_x, end_y 제외한 정보를 볼 수 있음
    
    numerical_features = []
    end_targets = []  # 각 이벤트의 end_x, end_y
    

    # Pre-calculate distances and angles for all events
    dxs = ex - sx
    dys = ey - sy
    distances = np.sqrt(dxs**2 + dys**2)
    angles = np.arctan2(dys, dxs) / np.pi  # [-1, 1]
    
    # 8. 이전 이벤트들의 이동 방향 일관성 (최근 3개)
    direction_consistency = np.zeros(len(df))
    for i in range(3, len(df)):
        prev_angles = angles[i-3:i]
        if len(prev_angles) > 1:
            direction_consistency[i] = 1.0 - min(np.std(prev_angles), 1.0)
    
    # dt 계산 (이전 이벤트와의 시간 차이)
    dt = np.zeros(len(df))
    dt[1:] = time_seconds[1:] - time_seconds[:-1]
    dt = dt / (np.max(dt) + 1e-8)  # 정규화 (0~1 범위)
    
    # ========== 추가 시계열 패턴 피처 ==========
    # 최근 5개 이벤트의 통계
    window_size = 5
    recent_avg_x = np.zeros(len(df))
    recent_avg_y = np.zeros(len(df))
    recent_avg_speed = np.zeros(len(df))
    recent_avg_distance = np.zeros(len(df))
    recent_team_switch_count = np.zeros(len(df))  # 최근 5개 중 팀 전환 횟수
    recent_pass_ratio = np.zeros(len(df))  # 최근 5개 중 패스 비율
    recent_offensive_ratio = np.zeros(len(df))  # 최근 5개 중 공격 영역 비율
    
    for i in range(len(df)):
        start_idx = max(0, i - window_size)
        window_events = df.iloc[start_idx:i+1] if i > 0 else df.iloc[i:i+1]
        
        if len(window_events) > 0:
            # NaN 체크 및 대체
            start_x_vals = window_events['start_x'].values
            start_y_vals = window_events['start_y'].values
            start_x_vals = np.where(np.isnan(start_x_vals), 0.0, start_x_vals)
            start_y_vals = np.where(np.isnan(start_y_vals), 0.0, start_y_vals)
            
            recent_avg_x[i] = np.mean(start_x_vals) / 105.0
            recent_avg_y[i] = np.mean(start_y_vals) / 68.0
            
            # NaN 체크
            if np.isnan(recent_avg_x[i]) or np.isinf(recent_avg_x[i]):
                recent_avg_x[i] = 0.5  # 기본값 (필드 중앙)
            if np.isnan(recent_avg_y[i]) or np.isinf(recent_avg_y[i]):
                recent_avg_y[i] = 0.5  # 기본값 (필드 중앙)
            
            # 속도 계산 (거리/시간)
            if len(window_events) > 1:
                # NaN 체크 및 대체
                end_x_vals = window_events['end_x'].values
                end_y_vals = window_events['end_y'].values
                start_x_vals = window_events['start_x'].values
                start_y_vals = window_events['start_y'].values
                
                end_x_vals = np.where(np.isnan(end_x_vals), start_x_vals, end_x_vals)
                end_y_vals = np.where(np.isnan(end_y_vals), start_y_vals, end_y_vals)
                start_x_vals = np.where(np.isnan(start_x_vals), 0.0, start_x_vals)
                start_y_vals = np.where(np.isnan(start_y_vals), 0.0, start_y_vals)
                
                window_distances = np.sqrt(
                    (end_x_vals - start_x_vals)**2 +
                    (end_y_vals - start_y_vals)**2
                )
                window_distances = np.where(np.isnan(window_distances), 0.0, window_distances)
                
                window_times = window_events['time_seconds'].values
                window_times = np.where(np.isnan(window_times), 0.0, window_times)
                window_dt = np.diff(window_times)
                window_dt = np.where(window_dt > 0, window_dt, 1e-8)
                window_speeds = window_distances[:-1] / window_dt
                window_speeds = np.where(np.isnan(window_speeds) | np.isinf(window_speeds), 0.0, window_speeds)
                if len(window_speeds) > 0:
                    avg_speed = np.mean(window_speeds)
                    recent_avg_speed[i] = (avg_speed / 10.0) if not np.isnan(avg_speed) and not np.isinf(avg_speed) else 0.0
                else:
                    recent_avg_speed[i] = 0.0
                
                if len(window_distances) > 0:
                    avg_dist = np.mean(window_distances)
                    recent_avg_distance[i] = (avg_dist / 105.0) if not np.isnan(avg_dist) and not np.isinf(avg_dist) else 0.0
                else:
                    recent_avg_distance[i] = 0.0
            else:
                recent_avg_speed[i] = 0.0
                recent_avg_distance[i] = 0.0
            
            # 팀 전환 횟수
            if len(window_events) > 1:
                team_changes = (window_events['team_id'].values[1:] != window_events['team_id'].values[:-1]).sum()
                recent_team_switch_count[i] = team_changes / max(min(window_size, len(window_events)), 1.0)
            # NaN 체크
            if np.isnan(recent_team_switch_count[i]) or np.isinf(recent_team_switch_count[i]):
                recent_team_switch_count[i] = 0.0
            else:
                recent_team_switch_count[i] = 0.0
            
            # 패스 비율
            if len(window_events) > 0:
                pass_count = (window_events['type_name'].isin(['Pass', 'Pass_Freekick', 'Cross'])).sum()
                recent_pass_ratio[i] = pass_count / max(len(window_events), 1.0)
                # NaN 체크
                if np.isnan(recent_pass_ratio[i]) or np.isinf(recent_pass_ratio[i]):
                    recent_pass_ratio[i] = 0.0
            else:
                recent_pass_ratio[i] = 0.0
            
            # 공격 영역 비율 (공격 반쪽)
            if i > 0:
                window_attacking = is_attacking_half[start_idx:i+1]
                if len(window_attacking) > 0:
                    recent_offensive_ratio[i] = window_attacking.sum() / max(len(window_attacking), 1.0)
                    # NaN 체크
                    if np.isnan(recent_offensive_ratio[i]) or np.isinf(recent_offensive_ratio[i]):
                        recent_offensive_ratio[i] = 0.5
                else:
                    recent_offensive_ratio[i] = 0.5  # 기본값
            else:
                recent_offensive_ratio[i] = 0.5  # 기본값
    
    # 공격/수비 전환 관련 피처
    team_switch_interval = np.zeros(len(df))  # 마지막 팀 전환 후 경과 이벤트 수
    for i in range(1, len(df)):
        if team_ids[i] != team_ids[i-1]:
            team_switch_interval[i] = 0
        else:
            team_switch_interval[i] = team_switch_interval[i-1] + 1
    team_switch_interval = team_switch_interval / max(50.0, 1.0)  # 정규화
    # NaN 체크
    team_switch_interval = np.where(np.isnan(team_switch_interval) | np.isinf(team_switch_interval), 
                                    0.0, team_switch_interval)
    
    # 시간대별 패턴 (경기 시간 기준)
    # 전반/후반 구분은 이미 period_id로 있음
    # 추가로 경기 내 상대 시간 (0~1)
    period_time_ratio = np.zeros(len(df))
    if len(time_seconds) > 1:
        # NaN 체크
        time_seconds_clean = np.where(np.isnan(time_seconds), 0.0, time_seconds)
        for period in [1, 2]:
            period_mask = period_ids == period
            if period_mask.sum() > 0:
                period_times = time_seconds_clean[period_mask]
                period_min = period_times.min()
                period_max = period_times.max()
                if period_max > period_min:
                    period_time_ratio[period_mask] = (period_times - period_min) / (period_max - period_min)
                # NaN 체크
                period_time_ratio[period_mask] = np.where(
                    np.isnan(period_time_ratio[period_mask]) | np.isinf(period_time_ratio[period_mask]),
                    0.5, period_time_ratio[period_mask]
                )
    
    # 액션 타입 시퀀스 패턴 (최근 3개 액션 타입의 다양성)
    action_type_diversity = np.zeros(len(df))
    for i in range(2, len(df)):
        recent_types = type_names[i-2:i+1]
        # NaN 체크
        recent_types = recent_types[~pd.isna(recent_types)] if hasattr(pd, 'isna') else recent_types
        if len(recent_types) > 0:
            unique_types = len(np.unique(recent_types))
            action_type_diversity[i] = unique_types / max(len(recent_types), 1.0)  # 0~1
        else:
            action_type_diversity[i] = 0.0
    
    # 상대 팀 ID 계산 (같은 경기 내 다른 팀)
    opponent_team_ids = np.zeros(len(df), dtype=int)
    for game_id_val in df['game_id'].unique():
        game_mask = df['game_id'] == game_id_val
        game_teams = df[game_mask]['team_id'].unique()
        if len(game_teams) == 2:
            for i in np.where(game_mask)[0]:
                opponent_team_ids[i] = game_teams[game_teams != team_ids[i]][0] if len(game_teams[game_teams != team_ids[i]]) > 0 else team_ids[i]
        else:
            opponent_team_ids[game_mask] = team_ids[game_mask]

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
        
        # Global stats 피처 (선수, 팀, 액션, 구역, 경기)
        # 해당 경기 "이전까지의" 누적 통계만 사용 (Data Leakage 방지)
        game_cumulative = get_game_cumulative_stats(game_id, global_stats)
        player_feats = get_player_stats_features(player_ids[i], game_cumulative)  # 8개
        team_feats = get_team_stats_features(team_ids[i], game_cumulative)  # 8개
        # 상대 팀 통계 추가
        opponent_team_feats = get_team_stats_features(opponent_team_ids[i], game_cumulative)  # 8개
        # NaN 체크 및 대체
        opponent_team_feats = np.array(opponent_team_feats, dtype="float32")
        opponent_team_feats = np.where(np.isnan(opponent_team_feats), 0.0, opponent_team_feats)
        opponent_team_feats = np.where(np.isinf(opponent_team_feats), 0.0, opponent_team_feats)
        opponent_team_feats = opponent_team_feats.tolist()
        action_feats = get_action_stats_features(type_names[i], game_cumulative)  # 3개
        zone_feats = get_zone_stats_features(raw_sx[i], raw_sy[i], game_cumulative)  # 3개
        game_feats = get_game_stats_features(game_id, team_ids[i], game_cumulative, match_info_dict)  # 3개
        
        # 경기 내 실시간 통계 (현재 이벤트 이전까지)
        # 에피소드/경기/시즌 통계 구분: game_id로 경기, game_episode로 에피소드 구분
        if game_episode:
            ingame_feats = get_ingame_stats_features(
                game_id, game_episode, i, player_ids[i], team_ids[i], global_stats
            )  # 15개 (에피소드 5 + 경기 5 + 시즌 5)
        else:
            ingame_feats = [0.0] * 15  # 기본값
        
        # 현재 이벤트의 입력 (총 90개 numerical features = 41 기본 + 33 global stats + 15 에피소드/경기/시즌 + 1 game_day)
        feat = [
            sx[i], sy[i],  # 현재 이벤트의 start 좌표
            ex[i], ey[i],  # 현재 이벤트의 end_x, end_y (학습 시 마스킹됨)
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
            # 에피소드 내 피처들 (10개)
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
            # 시계열 패턴 피처들 (8개)
            recent_avg_x[i],  # 최근 5개 이벤트 평균 x
            recent_avg_y[i],  # 최근 5개 이벤트 평균 y
            recent_avg_speed[i],  # 최근 5개 이벤트 평균 속도
            recent_avg_distance[i],  # 최근 5개 이벤트 평균 거리
            recent_team_switch_count[i],  # 최근 5개 중 팀 전환 횟수
            recent_pass_ratio[i],  # 최근 5개 중 패스 비율
            recent_offensive_ratio[i],  # 최근 5개 중 공격 영역 비율
            team_switch_interval[i],  # 마지막 팀 전환 후 경과 이벤트 수
            # 시간대별 패턴 (2개)
            period_time_ratio[i],  # 경기 내 상대 시간 (전반/후반 내)
            action_type_diversity[i],  # 최근 3개 액션 타입 다양성
            # Global stats 피처들 (33개 = 25 + 8 상대팀)
            *player_feats,  # 선수 통계 (8개)
            *team_feats,  # 팀 통계 (8개)
            *opponent_team_feats,  # 상대 팀 통계 (8개)
            *action_feats,  # 액션 타입 통계 (3개)
            *zone_feats,  # 위치 구역 통계 (3개)
            *game_feats,  # 경기 통계 (3개)
            # 경기 내 실시간 통계 (15개)
            *ingame_feats,  # 경기 내 통계 (에피소드 5 + 경기 5 + 시즌 5)
        ]
        # NaN/Inf 체크 및 대체
        feat = np.array(feat, dtype="float32")
        feat = np.where(np.isnan(feat), 0.0, feat)
        feat = np.where(np.isinf(feat), 0.0, feat)
        numerical_features.append(feat.tolist())
        
        # 타겟: 현재 이벤트의 end_x, end_y
        end_targets.append([ex[i], ey[i]])
    
    # 최종 검증
    numerical_features_array = np.array(numerical_features, dtype="float32")
    numerical_features_array = np.where(np.isnan(numerical_features_array), 0.0, numerical_features_array)
    numerical_features_array = np.where(np.isinf(numerical_features_array), 0.0, numerical_features_array)
    
    return {
        'numerical_features': numerical_features_array,  # [N_events, 90] (새 피처 포함)
        'end_targets': np.array(end_targets, dtype="float32"),  # [N_events, 2] 각 이벤트의 end_x, end_y
        'type_result_combined': type_result_combined,
        'team_ids': team_ids,
        'player_ids': player_ids,
        'is_home': is_home,
        'period_ids': period_ids,  # 전반=1, 후반=2
        'zone_x': zone_x,  # x 방향 구역 (0=수비, 1=중앙, 2=공격)
        'zone_y': zone_y,  # y 방향 구역 (0=왼쪽, 1=중앙, 2=오른쪽)
        # match_info features (에피소드 전체에 동일)
        'season_id': season_id,
        'competition_id': competition_id,
        'game_day': game_day,
        'venue': venue
    }


def save_vocab_info(vocab_info, filepath="vocab_info.json"):
    """Vocab 정보를 JSON 파일로 저장"""
    # 딕셔너리의 키를 문자열로 변환 (JSON 호환)
    vocab_dict = {
        'type_result_to_idx': {str(k): int(v) for k, v in vocab_info['type_result_to_idx'].items()},
        'team_id_to_idx': {str(k): int(v) for k, v in vocab_info['team_id_to_idx'].items()},
        'player_id_to_idx': {str(k): int(v) for k, v in vocab_info['player_id_to_idx'].items()},
        'season_id_to_idx': {str(k): int(v) for k, v in vocab_info['season_id_to_idx'].items()},
        'competition_id_to_idx': {str(k): int(v) for k, v in vocab_info['competition_id_to_idx'].items()},
        'venue_to_idx': {str(k): int(v) for k, v in vocab_info['venue_to_idx'].items()},
        'num_type_result': int(vocab_info['num_type_result']),
        'num_team_ids': int(vocab_info['num_team_ids']),
        'num_player_ids': int(vocab_info['num_player_ids']),
        'num_season_ids': int(vocab_info['num_season_ids']),
        'num_competition_ids': int(vocab_info['num_competition_ids']),
        'num_venues': int(vocab_info['num_venues']),
        'max_game_day': int(vocab_info['max_game_day']),
    }
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(vocab_dict, f, indent=2, ensure_ascii=False)
    print(f"Vocab 정보 저장 완료: {filepath}")


def load_vocab_info(filepath="vocab_info.json"):
    """저장된 Vocab 정보를 JSON 파일에서 로드"""
    if not os.path.exists(filepath):
        return None
    
    with open(filepath, 'r', encoding='utf-8') as f:
        vocab_dict = json.load(f)
    
    # 새 vocab이 없는 경우 (이전 버전 호환)
    if 'season_id_to_idx' not in vocab_dict:
        print("이전 버전의 vocab 파일입니다. 새로 생성합니다.")
        return None
    
    # 문자열 키를 원래 타입으로 복원
    vocab_info = {
        'type_result_to_idx': {k: int(v) for k, v in vocab_dict['type_result_to_idx'].items()},
        'team_id_to_idx': {int(k): int(v) for k, v in vocab_dict['team_id_to_idx'].items()},
        'player_id_to_idx': {int(k): int(v) for k, v in vocab_dict['player_id_to_idx'].items()},
        'season_id_to_idx': {int(k): int(v) for k, v in vocab_dict['season_id_to_idx'].items()},
        'competition_id_to_idx': {int(k): int(v) for k, v in vocab_dict['competition_id_to_idx'].items()},
        'venue_to_idx': {k: int(v) for k, v in vocab_dict['venue_to_idx'].items()},
        'num_type_result': vocab_dict['num_type_result'],
        'num_team_ids': vocab_dict['num_team_ids'],
        'num_player_ids': vocab_dict['num_player_ids'],
        'num_season_ids': vocab_dict['num_season_ids'],
        'num_competition_ids': vocab_dict['num_competition_ids'],
        'num_venues': vocab_dict['num_venues'],
        'max_game_day': vocab_dict['max_game_day'],
    }
    
    print(f"Vocab 정보 로드 완료: {filepath}")
    print(f"Vocab 크기: type_result={vocab_info['num_type_result']}, "
          f"team_id={vocab_info['num_team_ids']}, player_id={vocab_info['num_player_ids']}, "
          f"season_id={vocab_info['num_season_ids']}, competition_id={vocab_info['num_competition_ids']}, "
          f"venue={vocab_info['num_venues']}, max_game_day={vocab_info['max_game_day']}")
    
    return vocab_info


def load_all_episodes(train_dir, vocab_info=None, vocab_file="vocab_info.json", 
                      match_info_path=MATCH_INFO_PATH, global_stats_path=GLOBAL_STATS_PATH):
    """모든 에피소드 파일을 로드
    
    Args:
        train_dir: train 데이터 디렉토리
        vocab_info: 기존 vocab 정보 (None이면 수집)
        vocab_file: vocab 정보 저장 파일 경로
        match_info_path: match_info.csv 파일 경로
        global_stats_path: global_stats.json 파일 경로
    """
    episodes = []
    episode_paths = []
    
    # match_info 로드
    print("Match info 로드 중...")
    match_info_dict = load_match_info(match_info_path)
    print(f"총 {len(match_info_dict)}개의 경기 정보 로드 완료")
    
    # global_stats 로드
    print("Global stats 로드 중...")
    global_stats = load_global_stats(global_stats_path)
    if global_stats is not None:
        print(f"Global stats 로드 완료 (선수: {len(global_stats.get('player_stats', {}))}명, 팀: {len(global_stats.get('team_stats', {}))}개)")
    else:
        print("Global stats 파일이 없습니다. 기본값을 사용합니다.")
    
    # Vocab 정보 로드 또는 수집
    if vocab_info is None:
        # 저장된 vocab 정보가 있으면 로드
        vocab_info = load_vocab_info(vocab_file)
        
        if vocab_info is None:
            # Vocab 정보가 없으면 수집
            print("Vocab 정보를 수집합니다...")
            all_type_result_combined = set()
            all_team_ids = set()
            all_player_ids = set()
            all_season_ids = set()
            all_competition_ids = set()
            all_venues = set()
            max_game_day = 0
            
            # 모든 CSV 파일 찾기
            pattern = os.path.join(train_dir, "*", "*.csv")
            all_files = glob.glob(pattern)
            
            print(f"총 {len(all_files)}개의 에피소드 파일 발견")
            
            # 첫 번째 패스: vocab 수집 (모든 파일 확인)
            print("Vocab 수집 중...")
            for filepath in tqdm(all_files, desc="Vocab 수집"):
                data = load_episode_sequence(filepath, match_info_dict, global_stats)
                if data is not None:
                    all_type_result_combined.update(data['type_result_combined'])
                    all_team_ids.update(data['team_ids'])
                    all_player_ids.update(data['player_ids'])
                    all_season_ids.add(data['season_id'])
                    all_competition_ids.add(data['competition_id'])
                    all_venues.add(data['venue'])
                    max_game_day = max(max_game_day, data['game_day'])
            
            # Vocab 정렬 및 인덱스 매핑
            type_result_to_idx = {name: idx for idx, name in enumerate(sorted(all_type_result_combined))}
            team_id_to_idx = {tid: idx for idx, tid in enumerate(sorted(all_team_ids))}
            player_id_to_idx = {pid: idx for idx, pid in enumerate(sorted(all_player_ids))}
            season_id_to_idx = {sid: idx for idx, sid in enumerate(sorted(all_season_ids))}
            competition_id_to_idx = {cid: idx for idx, cid in enumerate(sorted(all_competition_ids))}
            venue_to_idx = {venue: idx for idx, venue in enumerate(sorted(all_venues))}
            
            vocab_info = {
                'type_result_to_idx': type_result_to_idx,
                'team_id_to_idx': team_id_to_idx,
                'player_id_to_idx': player_id_to_idx,
                'season_id_to_idx': season_id_to_idx,
                'competition_id_to_idx': competition_id_to_idx,
                'venue_to_idx': venue_to_idx,
                'num_type_result': len(type_result_to_idx),
                'num_team_ids': len(team_id_to_idx),
                'num_player_ids': len(player_id_to_idx),
                'num_season_ids': len(season_id_to_idx),
                'num_competition_ids': len(competition_id_to_idx),
                'num_venues': len(venue_to_idx),
                'max_game_day': max_game_day,
            }
            
            # Vocab 정보 저장
            save_vocab_info(vocab_info, vocab_file)
        else:
            print("저장된 Vocab 정보를 사용합니다.")
    
    # Vocab 정보 사용
    type_result_to_idx = vocab_info['type_result_to_idx']
    team_id_to_idx = vocab_info['team_id_to_idx']
    player_id_to_idx = vocab_info['player_id_to_idx']
    season_id_to_idx = vocab_info['season_id_to_idx']
    competition_id_to_idx = vocab_info['competition_id_to_idx']
    venue_to_idx = vocab_info['venue_to_idx']
    max_game_day = vocab_info['max_game_day']
    
    # 모든 CSV 파일 찾기
    pattern = os.path.join(train_dir, "*", "*.csv")
    all_files = glob.glob(pattern)
    
    print(f"총 {len(all_files)}개의 에피소드 파일 발견")
    
    # 두 번째 패스: 실제 데이터 로드
    for filepath in tqdm(all_files, desc="에피소드 로드 중"):
        data = load_episode_sequence(filepath, match_info_dict, global_stats)
        if data is not None and len(data['numerical_features']) > 1:
            # Categorical features를 인덱스로 변환
            # 각 이벤트마다 하나의 타임스텝
            type_result_indices = [type_result_to_idx.get(name, 0) for name in data['type_result_combined']]
            team_indices = [team_id_to_idx.get(tid, 0) for tid in data['team_ids']]
            player_indices = [player_id_to_idx.get(pid, 0) for pid in data['player_ids']]
            is_home_indices = data['is_home'].tolist()
            
            data['type_result_indices'] = np.array(type_result_indices, dtype="int64")
            data['team_indices'] = np.array(team_indices, dtype="int64")
            data['player_indices'] = np.array(player_indices, dtype="int64")
            data['is_home_indices'] = np.array(is_home_indices, dtype="int64")
            
            # 위치 기반 feature 인덱스
            # period_id: 1 또는 2 -> 0 또는 1로 변환
            data['period_indices'] = np.array(data['period_ids'] - 1, dtype="int64")
            data['zone_x_indices'] = np.array(data['zone_x'], dtype="int64")
            data['zone_y_indices'] = np.array(data['zone_y'], dtype="int64")
            
            # match_info features를 인덱스로 변환 (에피소드 전체에 동일)
            data['season_idx'] = season_id_to_idx.get(data['season_id'], 0)
            data['competition_idx'] = competition_id_to_idx.get(data['competition_id'], 0)
            data['venue_idx'] = venue_to_idx.get(data['venue'], 0)
            # game_day는 정규화 (0~1 범위)
            data['game_day_norm'] = data['game_day'] / max(max_game_day, 1)
            
            episodes.append(data)
            episode_paths.append(filepath)
    
    print(f"로드된 에피소드 수: {len(episodes)}")
    
    return episodes, episode_paths, vocab_info


class MaskedEpisodeDataset(Dataset):
    """
    각 이벤트에서 이전 이벤트들의 정보를 보고 현재 이벤트의 end_x, end_y를 예측하는 데이터셋
    Transformer의 causal masking을 사용하여 각 위치에서 이전 정보만 볼 수 있음
    """
    def __init__(self, episodes, mask_prob=0.15, max_seq_len=512):
        self.episodes = episodes
        self.mask_prob = mask_prob  # 사용하지 않지만 호환성을 위해 유지
        self.max_seq_len = max_seq_len
    
    def __len__(self):
        return len(self.episodes)
    
    def __getitem__(self, idx):
        episode_data = self.episodes[idx]
        
        numerical_features = episode_data['numerical_features']  # [N_events, 14]
        end_targets = episode_data['end_targets']  # [N_events, 2] 각 이벤트의 end_x, end_y
        type_result_indices = episode_data['type_result_indices']  # [N_events]
        team_indices = episode_data['team_indices']  # [N_events]
        player_indices = episode_data['player_indices']  # [N_events]
        is_home_indices = episode_data['is_home_indices']  # [N_events]
        period_indices = episode_data['period_indices']  # [N_events]
        zone_x_indices = episode_data['zone_x_indices']  # [N_events]
        zone_y_indices = episode_data['zone_y_indices']  # [N_events]
        
        # match_info features (에피소드 전체에 동일)
        season_idx = episode_data['season_idx']
        competition_idx = episode_data['competition_idx']
        venue_idx = episode_data['venue_idx']
        game_day_norm = episode_data['game_day_norm']
        
        # 시퀀스 길이 제한
        seq_len = min(len(numerical_features), self.max_seq_len)
        numerical_features = numerical_features[:seq_len]
        end_targets = end_targets[:seq_len]
        type_result_indices = type_result_indices[:seq_len]
        team_indices = team_indices[:seq_len]
        player_indices = player_indices[:seq_len]
        is_home_indices = is_home_indices[:seq_len]
        period_indices = period_indices[:seq_len]
        zone_x_indices = zone_x_indices[:seq_len]
        zone_y_indices = zone_y_indices[:seq_len]
        
        # 각 이벤트에서 이전 이벤트들의 정보를 보고 현재 이벤트의 end_x, end_y를 예측
        # Causal masking으로 각 위치에서 이전 정보만 볼 수 있음
        # 타겟: 각 이벤트의 end_x, end_y (모든 이벤트에 대해)
        
        return {
            'numerical_features': torch.tensor(numerical_features, dtype=torch.float32),  # [N_events, 14]
            'type_result_indices': torch.tensor(type_result_indices, dtype=torch.long),  # [N_events]
            'team_indices': torch.tensor(team_indices, dtype=torch.long),  # [N_events]
            'player_indices': torch.tensor(player_indices, dtype=torch.long),  # [N_events]
            'is_home_indices': torch.tensor(is_home_indices, dtype=torch.long),  # [N_events]
            'period_indices': torch.tensor(period_indices, dtype=torch.long),  # [N_events]
            'zone_x_indices': torch.tensor(zone_x_indices, dtype=torch.long),  # [N_events]
            'zone_y_indices': torch.tensor(zone_y_indices, dtype=torch.long),  # [N_events]
            'end_targets': torch.tensor(end_targets, dtype=torch.float32),  # [N_events, 2] 각 이벤트의 end_x, end_y
            'length': seq_len,
            # match_info features (에피소드 전체에 동일, 스칼라)
            'season_idx': torch.tensor(season_idx, dtype=torch.long),
            'competition_idx': torch.tensor(competition_idx, dtype=torch.long),
            'venue_idx': torch.tensor(venue_idx, dtype=torch.long),
            'game_day_norm': torch.tensor(game_day_norm, dtype=torch.float32),
        }


def collate_fn(batch):
    """배치를 패딩하여 묶기"""
    numerical_features_list = [item['numerical_features'] for item in batch]
    type_result_indices_list = [item['type_result_indices'] for item in batch]
    team_indices_list = [item['team_indices'] for item in batch]
    player_indices_list = [item['player_indices'] for item in batch]
    is_home_indices_list = [item['is_home_indices'] for item in batch]
    period_indices_list = [item['period_indices'] for item in batch]
    zone_x_indices_list = [item['zone_x_indices'] for item in batch]
    zone_y_indices_list = [item['zone_y_indices'] for item in batch]
    end_targets_list = [item['end_targets'] for item in batch]  # 각각 [N_events, 2]
    lengths = torch.tensor([item['length'] for item in batch], dtype=torch.long)
    
    # match_info features (에피소드 전체에 동일, 스칼라)
    season_indices = torch.stack([item['season_idx'] for item in batch])  # [B]
    competition_indices = torch.stack([item['competition_idx'] for item in batch])  # [B]
    venue_indices = torch.stack([item['venue_idx'] for item in batch])  # [B]
    game_day_norms = torch.stack([item['game_day_norm'] for item in batch])  # [B]
    
    # 시퀀스 패딩
    padded_numerical_features = pad_sequence(numerical_features_list, batch_first=True)  # [B, T, 14]
    padded_type_result_indices = pad_sequence(type_result_indices_list, batch_first=True, padding_value=0)  # [B, T]
    padded_team_indices = pad_sequence(team_indices_list, batch_first=True, padding_value=0)  # [B, T]
    padded_player_indices = pad_sequence(player_indices_list, batch_first=True, padding_value=0)  # [B, T]
    padded_is_home_indices = pad_sequence(is_home_indices_list, batch_first=True, padding_value=0)  # [B, T]
    padded_period_indices = pad_sequence(period_indices_list, batch_first=True, padding_value=0)  # [B, T]
    padded_zone_x_indices = pad_sequence(zone_x_indices_list, batch_first=True, padding_value=0)  # [B, T]
    padded_zone_y_indices = pad_sequence(zone_y_indices_list, batch_first=True, padding_value=0)  # [B, T]
    padded_end_targets = pad_sequence(end_targets_list, batch_first=True)  # [B, T, 2]
    
    return {
        'numerical_features': padded_numerical_features,
        'type_result_indices': padded_type_result_indices,
        'team_indices': padded_team_indices,
        'player_indices': padded_player_indices,
        'is_home_indices': padded_is_home_indices,
        'period_indices': padded_period_indices,
        'zone_x_indices': padded_zone_x_indices,
        'zone_y_indices': padded_zone_y_indices,
        'end_targets': padded_end_targets,  # [B, T, 2] 각 이벤트의 end_x, end_y
        'lengths': lengths,
        # match_info features
        'season_indices': season_indices,
        'competition_indices': competition_indices,
        'venue_indices': venue_indices,
        'game_day_norms': game_day_norms,
    }


class PositionalEncoding(nn.Module):
    """위치 인코딩"""
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        # x: [B, T, d_model]
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerDecoderModel(nn.Module):
    """Transformer Decoder-only 모델 (LLM 스타일)
    - Decoder-only 구조로 각 위치에서 이전 정보만 보고 현재 위치의 end_x, end_y 예측
    - Causal masking으로 미래 정보를 보지 못하도록 함
    - memory=tgt로 설정하여 self-attention with causal masking 구현
    """
    def __init__(self, d_model=128, nhead=8, num_layers=4, dim_feedforward=512, 
                 dropout=0.1, max_seq_len=512, 
                 num_type_result=100, num_team_ids=100, num_player_ids=1000,
                 num_season_ids=10, num_competition_ids=10, num_venues=50):
        super().__init__()
        self.d_model = d_model
        
        # Embedding 차원을 vocab 크기에 맞춰 직접 할당
        # vocab 크기가 고정되어 있으므로 필요한 만큼만 할당
        
        # 각 vocab에 적절한 embedding 차원 할당
        # type_result (42): 중간 크기, 32 차원
        # player_id (446): 큰 vocab, 64 차원
        # team_id (12): 작은 vocab, 16 차원
        # is_home (2): 매우 작음, 2 차원
        # season_id: 작은 vocab, 4 차원
        # competition_id: 작은 vocab, 4 차원
        # venue: 중간 크기, 16 차원
        # period (2): 전반/후반, 4 차원
        # zone_x (3): 수비/중앙/공격, 8 차원
        # zone_y (3): 왼쪽/중앙/오른쪽, 8 차원
        
        type_result_embed_dim = 32
        player_embed_dim = 64
        team_embed_dim = 16
        is_home_embed_dim = 2
        season_embed_dim = 4
        competition_embed_dim = 4
        venue_embed_dim = 16
        period_embed_dim = 4
        zone_x_embed_dim = 8
        zone_y_embed_dim = 8
        
        # 총 embedding 차원
        total_embed_dim = (type_result_embed_dim + player_embed_dim + team_embed_dim + 
                          is_home_embed_dim + season_embed_dim + competition_embed_dim + venue_embed_dim +
                          period_embed_dim + zone_x_embed_dim + zone_y_embed_dim)
        
        # Numerical features projection을 위한 남은 차원
        remaining_dim = d_model - total_embed_dim
        
        # 남은 차원이 너무 작으면 조정
        if remaining_dim < 32:
            # embedding 차원을 줄여서 numerical에 충분한 공간 확보
            # player_id가 가장 크므로 여기서 조정
            reduction = 32 - remaining_dim
            player_embed_dim = max(32, player_embed_dim - reduction)
            remaining_dim = d_model - (type_result_embed_dim + player_embed_dim + team_embed_dim + 
                                       is_home_embed_dim + season_embed_dim + competition_embed_dim + venue_embed_dim +
                                       period_embed_dim + zone_x_embed_dim + zone_y_embed_dim)
        
        self.type_result_embedding = nn.Embedding(num_type_result, type_result_embed_dim)
        self.team_embedding = nn.Embedding(num_team_ids, team_embed_dim)
        self.player_embedding = nn.Embedding(num_player_ids, player_embed_dim)
        self.is_home_embedding = nn.Embedding(2, is_home_embed_dim)  # True/False
        
        # 위치 기반 embeddings
        self.period_embedding = nn.Embedding(2, period_embed_dim)  # 전반=0, 후반=1
        self.zone_x_embedding = nn.Embedding(3, zone_x_embed_dim)  # 수비=0, 중앙=1, 공격=2
        self.zone_y_embedding = nn.Embedding(3, zone_y_embed_dim)  # 왼쪽=0, 중앙=1, 오른쪽=2
        
        # match_info embeddings
        self.season_embedding = nn.Embedding(num_season_ids, season_embed_dim)
        self.competition_embedding = nn.Embedding(num_competition_ids, competition_embed_dim)
        self.venue_embedding = nn.Embedding(num_venues, venue_embed_dim)
        
        # Numerical features projection
        # 41 기본 피처 + 33 global stats + 15 에피소드/경기/시즌 = 89개
        # game_day_norm은 forward에서 추가되어 총 90개
        num_numerical_features = 90  # 41 기본 + 33 global stats + 15 에피소드/경기/시즌 + 1 game_day (forward에서 추가)
        numerical_embed_dim = remaining_dim
        self.numerical_projection = nn.Linear(num_numerical_features, numerical_embed_dim)
        
        print(f"Embedding 차원: type_result={type_result_embed_dim}, player={player_embed_dim}, "
              f"team={team_embed_dim}, is_home={is_home_embed_dim}, period={period_embed_dim}, "
              f"zone_x={zone_x_embed_dim}, zone_y={zone_y_embed_dim}, "
              f"season={season_embed_dim}, competition={competition_embed_dim}, venue={venue_embed_dim}, "
              f"numerical={numerical_embed_dim}")
        
        # 위치 인코딩
        self.pos_encoder = PositionalEncoding(d_model, max_len=max_seq_len, dropout=dropout)
        
        # Transformer Decoder-only 구조 (LLM 스타일)
        # Decoder layer를 사용하되, memory=tgt로 설정하여 self-attention with causal masking 구현
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # 출력 프로젝션 (더 깊은 MLP Head)
        self.output_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2)
        )
        
        # Causal mask를 위한 함수
        self._init_weights()
    
    def _init_weights(self):
        """가중치 초기화 - 더 안전한 초기화"""
        for name, p in self.named_parameters():
            if p.dim() > 1:
                # 출력 레이어는 더 작은 범위로 초기화
                if 'output_head' in name:
                    nn.init.xavier_uniform_(p, gain=0.1)  # 작은 gain으로 안정성 향상
                else:
                    nn.init.xavier_uniform_(p)
            elif 'bias' in name:
                nn.init.constant_(p, 0.0)
    
    def generate_causal_mask(self, seq_len, device):
        """Causal mask 생성 (자기 자신 이후의 토큰을 보지 못하도록)"""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        return mask.bool()
    
    def forward(self, numerical_features, type_result_indices, team_indices, player_indices, is_home_indices,
                period_indices, zone_x_indices, zone_y_indices,
                season_indices, competition_indices, venue_indices, game_day_norms, lengths=None, mask_current_end=True):
        """
        numerical_features: [B, T, 14] numerical features (위치 feature 포함)
        type_result_indices: [B, T] type_name과 result_name 합친 인덱스
        team_indices: [B, T] team_id 인덱스
        player_indices: [B, T] player_id 인덱스
        is_home_indices: [B, T] is_home 인덱스 (0 or 1)
        period_indices: [B, T] 전반=0, 후반=1
        zone_x_indices: [B, T] 수비=0, 중앙=1, 공격=2
        zone_y_indices: [B, T] 왼쪽=0, 중앙=1, 오른쪽=2
        season_indices: [B] season_id 인덱스 (에피소드 전체에 동일)
        competition_indices: [B] competition_id 인덱스 (에피소드 전체에 동일)
        venue_indices: [B] venue 인덱스 (에피소드 전체에 동일)
        game_day_norms: [B] game_day 정규화 값 (에피소드 전체에 동일)
        lengths: [B] 실제 시퀀스 길이
        mask_current_end: 현재 위치의 end_x, end_y를 마스킹할지 여부 (학습 시 True)
        """
        B, T, _ = numerical_features.size()
        
        # 현재 위치의 end_x, end_y를 마스킹 (학습 시)
        if mask_current_end:
            # 각 위치에서 자기 자신의 end_x, end_y를 0으로 마스킹 (벡터화된 연산)
            masked_features = numerical_features.clone()
            # end_x, end_y는 인덱스 2, 3 - 모든 배치와 모든 타임스텝에 대해 한 번에 마스킹
            masked_features[:, :, 2] = 0.0  # end_x 마스킹 [B, T]
            masked_features[:, :, 3] = 0.0  # end_y 마스킹 [B, T]
            numerical_features = masked_features
        
        # game_day_norm을 시퀀스로 확장하여 numerical_features에 추가
        # game_day_norms: [B] -> [B, T, 1]
        game_day_expanded = game_day_norms.unsqueeze(1).unsqueeze(2).expand(B, T, 1)
        numerical_features_with_game_day = torch.cat([numerical_features, game_day_expanded], dim=-1)  # [B, T, 15]
        
        # Categorical embeddings
        type_result_emb = self.type_result_embedding(type_result_indices)  # [B, T, type_result_embed_dim]
        team_emb = self.team_embedding(team_indices)  # [B, T, team_embed_dim]
        player_emb = self.player_embedding(player_indices)  # [B, T, player_embed_dim]
        is_home_emb = self.is_home_embedding(is_home_indices)  # [B, T, is_home_embed_dim]
        
        # 위치 기반 embeddings
        period_emb = self.period_embedding(period_indices)  # [B, T, period_embed_dim]
        zone_x_emb = self.zone_x_embedding(zone_x_indices)  # [B, T, zone_x_embed_dim]
        zone_y_emb = self.zone_y_embedding(zone_y_indices)  # [B, T, zone_y_embed_dim]
        
        # match_info embeddings (에피소드 전체에 동일)
        # [B] -> [B, 1, embed_dim] -> [B, T, embed_dim]
        season_emb = self.season_embedding(season_indices).unsqueeze(1).expand(-1, T, -1)  # [B, T, season_embed_dim]
        competition_emb = self.competition_embedding(competition_indices).unsqueeze(1).expand(-1, T, -1)  # [B, T, competition_embed_dim]
        venue_emb = self.venue_embedding(venue_indices).unsqueeze(1).expand(-1, T, -1)  # [B, T, venue_embed_dim]
        
        # Numerical features projection (game_day_norm 포함)
        numerical_emb = self.numerical_projection(numerical_features_with_game_day)  # [B, T, numerical_embed_dim]
        
        # 모든 embedding 결합
        x_emb = torch.cat([numerical_emb, type_result_emb, team_emb, player_emb, is_home_emb,
                          period_emb, zone_x_emb, zone_y_emb,
                          season_emb, competition_emb, venue_emb], dim=-1)  # [B, T, d_model]
        
        # Embedding 범위 제한 (overflow 방지)
        x_emb = torch.clamp(x_emb, min=-10.0, max=10.0)
        
        # NaN 체크 및 대체
        if torch.isnan(x_emb).any() or torch.isinf(x_emb).any():
            x_emb = torch.where(torch.isnan(x_emb) | torch.isinf(x_emb), 
                               torch.zeros_like(x_emb), x_emb)
        
        # 위치 인코딩
        x_emb = self.pos_encoder(x_emb)
        
        # 위치 인코딩 후 범위 제한
        x_emb = torch.clamp(x_emb, min=-10.0, max=10.0)
        
        # Causal mask 생성
        # 각 위치 i에서 이전 위치들(0~i-1)과 자기 자신(i)을 볼 수 있도록
        # 자기 자신의 end_x, end_y는 입력에 없으므로 예측해야 함
        causal_mask = self.generate_causal_mask(T, x_emb.device)
        
        # Transformer Decoder-only (LLM 스타일)
        # memory=tgt로 설정하여 self-attention with causal masking 구현
        # causal mask를 사용하여 각 위치에서 이전 정보만 볼 수 있도록 함
        # 각 위치 i에서:
        # - 이전 위치들(0~i-1)의 모든 정보 (start_x, start_y, end_x, end_y 포함)를 attention으로 볼 수 있음
        # - 현재 위치(i)의 정보 (start_x, start_y, 다른 feature들)를 볼 수 있음
        # - 현재 위치(i)의 end_x, end_y는 마스킹되어 있으므로 예측해야 함
        output = self.transformer_decoder(
            tgt=x_emb,
            memory=x_emb,  # memory=tgt로 설정하여 self-attention 구현
            tgt_mask=causal_mask,  # Causal masking으로 미래 토큰을 보지 못하도록
            memory_mask=None
        )  # [B, T, d_model]
        
        # Transformer 출력 범위 제한
        if torch.isnan(output).any() or torch.isinf(output).any():
            output = torch.where(torch.isnan(output) | torch.isinf(output), 
                                torch.zeros_like(output), output)
        output = torch.clamp(output, min=-10.0, max=10.0)
        
        # 출력 프로젝션
        output = self.output_head(output)  # [B, T, 2]
        
        # 중간 단계에서 NaN 체크
        if torch.isnan(output).any() or torch.isinf(output).any():
            # NaN이 발생하면 0으로 대체 (최소한 학습이 계속되도록)
            output = torch.where(torch.isnan(output) | torch.isinf(output), 
                                torch.zeros_like(output), output)
        
        # 출력 범위 제한 (NaN/Inf 방지) - 더 보수적으로
        output = torch.clamp(output, min=-5.0, max=5.0)
        
        return output


def train_epoch(model, dataloader, optimizer, device, grad_clip=1.0):
    """한 에폭 학습 - Smooth L1 Loss (Huber Loss) 사용
    Causal masking으로 각 위치에서 이전 정보 + 현재 위치의 end_x, end_y 제외한 정보를 보고
    현재 이벤트의 end_x, end_y 예측
    마지막 이벤트도 포함하여 학습
    """
    model.train()
    total_loss = 0.0
    total_samples = 0
    
    # Smooth L1 Loss (Huber Loss) - 아웃라이어에 강건함
    smooth_l1_loss = nn.SmoothL1Loss(reduction='none', beta=0.1)
    
    for batch in tqdm(dataloader, desc="Training"):
        numerical_features = batch['numerical_features'].to(device)  # [B, T, 11] (start_x, start_y, end_x, end_y, time, dt, distance, angle, dx, dy, speed)
        type_result_indices = batch['type_result_indices'].to(device)  # [B, T]
        team_indices = batch['team_indices'].to(device)  # [B, T]
        player_indices = batch['player_indices'].to(device)  # [B, T]
        is_home_indices = batch['is_home_indices'].to(device)  # [B, T]
        period_indices = batch['period_indices'].to(device)  # [B, T]
        zone_x_indices = batch['zone_x_indices'].to(device)  # [B, T]
        zone_y_indices = batch['zone_y_indices'].to(device)  # [B, T]
        end_targets = batch['end_targets'].to(device)  # [B, T, 2] 각 이벤트의 end_x, end_y
        lengths = batch['lengths'].to(device)
        # match_info features
        season_indices = batch['season_indices'].to(device)  # [B]
        competition_indices = batch['competition_indices'].to(device)  # [B]
        venue_indices = batch['venue_indices'].to(device)  # [B]
        game_day_norms = batch['game_day_norms'].to(device)  # [B]
        
        # 입력 데이터 검증 (더 강력하게)
        if torch.isnan(numerical_features).any() or torch.isinf(numerical_features).any():
            print(f"Warning: NaN/Inf in numerical_features. Skipping batch.")
            continue
        if torch.isnan(end_targets).any() or torch.isinf(end_targets).any():
            print(f"Warning: NaN/Inf in end_targets. Skipping batch.")
            continue
        
        # 입력 데이터 범위 제한 (overflow 방지)
        numerical_features = torch.clamp(numerical_features, min=-100.0, max=100.0)
        end_targets = torch.clamp(end_targets, min=-10.0, max=10.0)
        
        # 첫 번째 배치에서 입력 데이터 확인
        if total_samples == 0:
            print(f"First batch - numerical_features shape: {numerical_features.shape}, "
                  f"min: {numerical_features.min().item():.4f}, max: {numerical_features.max().item():.4f}, "
                  f"mean: {numerical_features.mean().item():.4f}, std: {numerical_features.std().item():.4f}")
            print(f"First batch - end_targets shape: {end_targets.shape}, "
                  f"min: {end_targets.min().item():.4f}, max: {end_targets.max().item():.4f}")
        
        # Forward - Causal masking으로 각 위치에서 이전 정보 + 현재 위치의 end_x, end_y 제외한 정보를 봄
        outputs = model(numerical_features, type_result_indices, team_indices, player_indices, is_home_indices,
                       period_indices, zone_x_indices, zone_y_indices,
                       season_indices, competition_indices, venue_indices, game_day_norms, lengths, mask_current_end=True)  # [B, T, 2]
        
        # 모델 출력 NaN 체크
        if torch.isnan(outputs).any() or torch.isinf(outputs).any():
            print(f"ERROR: NaN/Inf in model outputs detected! Model is corrupted.")
            # 모델 가중치 체크
            nan_params = []
            for name, param in model.named_parameters():
                if torch.isnan(param).any() or torch.isinf(param).any():
                    nan_params.append(name)
            if nan_params:
                print(f"  NaN/Inf found in {len(nan_params)} parameters. Model needs to be reinitialized.")
                # 모델 재초기화
                model.apply(model._init_weights)
                print("  Model reinitialized.")
            continue
        
        # 각 이벤트에서 해당 이벤트의 end_x, end_y 예측
        # Causal masking으로 각 위치 i에서:
        # - 이전 위치들(0~i-1)의 모든 정보를 볼 수 있음
        # - 현재 위치(i)의 start_x, start_y, 다른 feature들을 볼 수 있음
        # - 현재 위치(i)의 end_x, end_y는 예측해야 함
        preds = outputs  # [B, T, 2]
        
        # Smooth L1 Loss (Huber Loss) 계산 - 아웃라이어에 강건
        loss_per_coord = smooth_l1_loss(preds, end_targets)  # [B, T, 2]
        loss_per_event = loss_per_coord.sum(dim=-1)  # [B, T] 각 이벤트의 loss
        
        # Loss NaN 체크
        if torch.isnan(loss_per_event).any():
            print(f"Warning: NaN in loss_per_event. Skipping batch.")
            continue
        
        # 패딩된 부분 제외 (실제 시퀀스 길이만큼만)
        batch_samples = 0
        
        # 마스크 생성 및 가중치 생성 (벡터화)
        B, T = loss_per_event.shape
        mask = torch.zeros(B, T, device=device)
        weights = torch.ones(B, T, device=device)  # 기본 가중치
        
        for b in range(B):
            seq_len = lengths[b].item()
            if seq_len > 0:
                mask[b, :seq_len] = 1.0
                batch_samples += seq_len
                # 마지막 이벤트에 더 높은 가중치 (실제 예측 대상)
                # 선형적으로 증가하는 가중치: 첫 이벤트 1.0, 마지막 이벤트 2.0
                if seq_len > 1:
                    weight_values = torch.linspace(1.0, 2.0, seq_len, device=device)
                    weights[b, :seq_len] = weight_values
        
        if batch_samples > 0:
            optimizer.zero_grad()
            # 가중치가 적용된 마스킹된 평균 loss
            weighted_sum = (mask * weights).sum()
            if weighted_sum > 0:
                weighted_loss = (loss_per_event * mask * weights).sum() / weighted_sum
            else:
                # 가중치 합이 0인 경우 (이론적으로는 발생하지 않아야 함)
                weighted_loss = (loss_per_event * mask).sum() / mask.sum()
            total_loss_value = weighted_loss
            
            # NaN 체크
            if torch.isnan(total_loss_value):
                print(f"Warning: NaN loss detected. Skipping batch.")
                continue
                
            total_loss_value.backward()
            
            # Gradient Clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            
            optimizer.step()
            
            total_loss += total_loss_value.item() * batch_samples
            total_samples += batch_samples
    
    return total_loss / total_samples if total_samples > 0 else 0.0


def validate(model, dataloader, device, return_predictions=False):
    """검증 - 마지막 이벤트의 end_x, end_y 유클리드 거리
    Causal masking으로 이전 이벤트들의 모든 정보 + 현재 이벤트의 end_x, end_y 제외한 정보를 보고
    마지막 이벤트의 end_x, end_y 예측
    
    Args:
        return_predictions: True면 예측값도 반환 (OOF용)
    """
    model.eval()
    all_last_dists = []
    all_predictions = []  # OOF 예측 저장용
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            numerical_features = batch['numerical_features'].to(device)  # [B, T, 11] (start_x, start_y, end_x, end_y, time, dt, distance, angle, dx, dy, speed)
            type_result_indices = batch['type_result_indices'].to(device)  # [B, T]
            team_indices = batch['team_indices'].to(device)  # [B, T]
            player_indices = batch['player_indices'].to(device)  # [B, T]
            is_home_indices = batch['is_home_indices'].to(device)  # [B, T]
            period_indices = batch['period_indices'].to(device)  # [B, T]
            zone_x_indices = batch['zone_x_indices'].to(device)  # [B, T]
            zone_y_indices = batch['zone_y_indices'].to(device)  # [B, T]
            end_targets = batch['end_targets'].to(device)  # [B, T, 2]
            lengths = batch['lengths'].to(device)
            # match_info features
            season_indices = batch['season_indices'].to(device)  # [B]
            competition_indices = batch['competition_indices'].to(device)  # [B]
            venue_indices = batch['venue_indices'].to(device)  # [B]
            game_day_norms = batch['game_day_norms'].to(device)  # [B]
            
            outputs = model(numerical_features, type_result_indices, team_indices, player_indices, is_home_indices,
                           period_indices, zone_x_indices, zone_y_indices,
                           season_indices, competition_indices, venue_indices, game_day_norms, lengths, mask_current_end=True)  # [B, T, 2]
            
            for b in range(numerical_features.size(0)):
                seq_len = lengths[b].item()
                if seq_len > 0:
                    # 마지막 이벤트의 end_x, end_y 예측
                    # Causal masking으로 마지막 위치에서 이전 이벤트들만 보고 예측
                    last_pred = outputs[b, seq_len - 1]  # [2] 마지막 이벤트의 end_x, end_y 예측
                    last_target = end_targets[b, seq_len - 1]  # [2] 실제 마지막 이벤트의 end_x, end_y
                    
                    # 정규화 해제
                    last_pred_denorm = last_pred.cpu().numpy() * np.array([105.0, 68.0])
                    last_target_denorm = last_target.cpu().numpy() * np.array([105.0, 68.0])
                    
                    # 유클리드 거리 계산 (검증 시에는 실제 거리 사용)
                    dist = np.sqrt(np.sum((last_pred_denorm - last_target_denorm) ** 2))
                    all_last_dists.append(dist)
                    
                    if return_predictions:
                        all_predictions.append(last_pred_denorm)
    
    mean_dist = np.mean(all_last_dists) if len(all_last_dists) > 0 else 0.0
    
    if return_predictions:
        return mean_dist, np.array(all_predictions)
    return mean_dist


def main():
    # 시드 고정 (재현성)
    set_seed(SEED)
    
    # 하이퍼파라미터
    N_FOLDS = 5
    EARLY_STOP_PATIENCE = 10  # validation loss가 10번 이상 증가하지 않으면 early stop
    
    # 데이터 로드
    print("=" * 50)
    print("데이터 로드 중...")
    episodes, episode_paths, vocab_info = load_all_episodes(TRAIN_DIR)
    
    print(f"Total episodes: {len(episodes)}")
    print("Train: 모든 이벤트의 end_x, end_y 학습 (마지막 이벤트 포함)")
    print("Valid: 마지막 이벤트의 end_x, end_y만 평가")
    
    # 5-Fold Cross-Validation
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    
    # OOF 예측 저장용
    oof_predictions = np.zeros((len(episodes), 2))  # [N_episodes, 2] (end_x, end_y)
    oof_indices = np.zeros(len(episodes), dtype=bool)  # 어떤 에피소드가 OOF에 포함되었는지
    
    # 각 Fold별로 학습
    for fold in range(N_FOLDS):
        print("\n" + "=" * 50)
        print(f"Fold {fold + 1}/{N_FOLDS}")
        print("=" * 50)
        
        # Fold 분할
        train_idx, valid_idx = list(kf.split(episodes))[fold]
        
        episodes_train = [episodes[i] for i in train_idx]
        episodes_valid = [episodes[i] for i in valid_idx]
        
        print(f"Train episodes: {len(episodes_train)}")
        print(f"Valid episodes: {len(episodes_valid)}")
        
        # Dataset & DataLoader
        train_dataset = MaskedEpisodeDataset(
            episodes_train, 
            mask_prob=MASK_PROB, 
            max_seq_len=MAX_SEQ_LEN
        )
        
        valid_dataset = MaskedEpisodeDataset(
            episodes_valid, 
            mask_prob=MASK_PROB, 
            max_seq_len=MAX_SEQ_LEN
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=0
        )
        
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0
        )
        
        # 모델 생성
        print("모델 생성 중...")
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
        
        print(f"모델 파라미터 수: {sum(p.numel() for p in model.parameters()):,}")
        
        # Optimizer
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
        
        # Learning Rate Scheduler with Warmup
        def lr_lambda(epoch):
            if epoch < WARMUP_EPOCHS:
                # Linear warmup
                return (epoch + 1) / WARMUP_EPOCHS
            else:
                # Cosine annealing after warmup
                progress = (epoch - WARMUP_EPOCHS) / (EPOCHS - WARMUP_EPOCHS)
                return 0.5 * (1 + np.cos(np.pi * progress))
        
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        
        # 학습
        print("학습 시작...")
        print(f"Warmup: {WARMUP_EPOCHS} epochs, Gradient Clipping: {GRAD_CLIP}")
        best_dist = float("inf")
        best_model_state = None
        patience_counter = 0  # Early stopping 카운터
        
        for epoch in range(1, EPOCHS + 1):
            current_lr = optimizer.param_groups[0]['lr']
            print(f"\n[Epoch {epoch}/{EPOCHS}] LR: {current_lr:.6f}")
            
            train_loss = train_epoch(model, train_loader, optimizer, DEVICE, grad_clip=GRAD_CLIP)
            valid_dist = validate(model, valid_loader, DEVICE)
            
            scheduler.step()
            
            print(f"Train Loss (Smooth L1): {train_loss:.6f}")
            print(f"Valid Mean Dist (Last Event): {valid_dist:.4f}")
            
            if valid_dist < best_dist:
                best_dist = valid_dist
                best_model_state = model.state_dict().copy()
                patience_counter = 0  # 개선되면 카운터 리셋
                print(f" --> Best model updated! (dist={best_dist:.4f})")
            else:
                patience_counter += 1
                print(f" --> No improvement. Patience: {patience_counter}/{EARLY_STOP_PATIENCE}")
                
                # Early stopping
                if patience_counter >= EARLY_STOP_PATIENCE:
                    print(f"\nEarly stopping at epoch {epoch} (patience={EARLY_STOP_PATIENCE})")
                    break
        
        # Best 모델 로드
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
            print(f"\nBest validation distance: {best_dist:.4f}")
        
        # 모델 저장
        model_path = f"transformer_decoder_fold{fold + 1}.pth"
        torch.save(best_model_state, model_path)
        print(f"모델 저장 완료: {model_path}")
        
        # OOF 예측 생성
        print("OOF 예측 생성 중...")
        _, oof_preds = validate(model, valid_loader, DEVICE, return_predictions=True)
        
        # OOF 예측 저장
        oof_predictions[valid_idx] = oof_preds
        oof_indices[valid_idx] = True
        
        print(f"Fold {fold + 1} 완료!")
    
    # OOF 결과 저장
    print("\n" + "=" * 50)
    print("OOF 결과 저장 중...")
    
    # OOF 예측을 DataFrame으로 저장
    oof_df = pd.DataFrame({
        'episode_idx': np.arange(len(episodes)),
        'end_x': oof_predictions[:, 0],
        'end_y': oof_predictions[:, 1],
        'is_oof': oof_indices
    })
    oof_df.to_csv("oof_predictions.csv", index=False)
    print("OOF 예측 저장 완료: oof_predictions.csv")
    
    # OOF 점수 계산 (전체 데이터에 대한)
    print("\n" + "=" * 50)
    
    # 실제 정답 추출 (마지막 이벤트) 및 Denormalization
    true_ends = []
    for ep in episodes:
        last_target = ep['end_targets'][-1] # [2] normalized
        true_ends.append(last_target)
    
    true_ends = np.array(true_ends)
    true_ends_denorm = true_ends * np.array([105.0, 68.0])
    
    # 유클리드 거리 계산
    diff = oof_predictions - true_ends_denorm
    dists = np.sqrt(np.sum(diff**2, axis=1))
    oof_score = np.mean(dists)
    
    print(f"Overall OOF Mean Euclidean Distance: {oof_score:.4f}")
    
    print("5-Fold Cross-Validation 완료!")
    print(f"총 {N_FOLDS}개의 모델이 저장되었습니다:")
    for fold in range(N_FOLDS):
        print(f"  - transformer_decoder_fold{fold + 1}.pth")


if __name__ == "__main__":
    main()

