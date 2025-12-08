import pandas as pd
from tqdm import tqdm
import os

def split_train_by_episode(train_csv_path='data/train.csv', output_dir='data/train'):
    """
    train.csv를 test와 동일한 구조로 에피소드별로 나눕니다.
    추가 기능:
    - episode 마지막 행동의 result_name이 Goal이면 그 팀의 score 컬럼 추가
    - score: 해당 행의 시점에서 해당 팀의 누적 점수
    - op_score: 해당 행의 시점에서 상대 팀의 누적 점수
    - player_yellow_card: 현재 이벤트의 플레이어가 Yellow_Card를 받았는지 (0 or 1)
    - team_yellow_card_count: 해당 행의 시점에서 해당 팀이 받은 누적 Yellow_Card 수
    - 같은 팀이 Second_Yellow_Card, Direct_Red_Card면 퇴장 카운트 추가
    
    구조:
    data/train/{game_id}/{game_episode}.csv
    
    Parameters:
    -----------
    train_csv_path : str
        원본 train.csv 경로
    output_dir : str
        출력 디렉토리 경로
    """
    print("train.csv 로드 중...")
    df = pd.read_csv(train_csv_path)
    
    print(f"총 데이터 수: {len(df)}")
    print(f"에피소드 수: {df['game_episode'].nunique()}")
    print(f"게임 수: {df['game_id'].nunique()}")
    
    # 출력 디렉토리 생성
    os.makedirs(output_dir, exist_ok=True)
    
    # game_id별로 그룹화하여 게임별 점수와 퇴장 카운트 추적
    game_groups = df.groupby('game_id')
    
    saved_count = 0
    
    # 각 게임별로 점수, 퇴장 카운트, Yellow_Card 카운트 초기화
    game_scores = {}  # {game_id: {team_id: score}}
    game_sendoffs = {}  # {game_id: {team_id: sendoff_count}}
    game_yellow_cards = {}  # {game_id: {team_id: yellow_card_count}}
    game_teams = {}  # {game_id: [team1, team2]} - 각 게임의 팀 목록
    
    for game_id, game_df in game_groups:
        # 게임 내 팀들 찾기
        teams = sorted(game_df['team_id'].unique())
        game_teams[game_id] = teams
        game_scores[game_id] = {team: 0 for team in teams}
        game_sendoffs[game_id] = {team: 0 for team in teams}
        game_yellow_cards[game_id] = {team: 0 for team in teams}
    
    # game_id, period_id, episode_id, time_seconds로 정렬하여 시간 순서대로 처리
    df_sorted = df.copy()
    df_sorted['episode_num'] = df_sorted['game_episode'].str.split('_').str[-1].astype(int)
    df_sorted = df_sorted.sort_values(['game_id', 'period_id', 'episode_num', 'time_seconds']).reset_index(drop=True)
    
    # game_episode별로 그룹화 (정렬된 순서대로)
    episode_groups = df_sorted.groupby('game_episode')
    
    for game_episode, episode_df in tqdm(episode_groups, desc="에피소드 분리 중"):
        # game_id 추출
        game_id = episode_df['game_id'].iloc[0]
        teams = game_teams[game_id]
        
        # episode_num 컬럼 제거 (원본 데이터에 없음)
        if 'episode_num' in episode_df.columns:
            episode_df = episode_df.drop('episode_num', axis=1)
        
        # time_seconds로 정렬
        episode_df = episode_df.sort_values('time_seconds').reset_index(drop=True)
        
        # 새로운 컬럼 초기화
        episode_df['score'] = 0
        episode_df['op_score'] = 0
        episode_df['player_yellow_card'] = 0
        episode_df['team_yellow_card_count'] = 0
        episode_df['sendoff_count'] = 0
        
        # 각 행을 시간 순서대로 처리하여 점수와 카드 정보 업데이트
        for idx, row in episode_df.iterrows():
            current_team = row['team_id']
            # 상대 팀 찾기 (team_id를 정확히 확인)
            opponent_team = teams[1] if current_team == teams[0] else teams[0]
            
            # 현재 행의 result_name과 type_name 확인
            result_name = str(row['result_name']) if pd.notna(row['result_name']) else ''
            type_name = str(row['type_name']) if pd.notna(row['type_name']) else ''
            
            # episode의 마지막 행동인지 확인 (Goal은 episode 마지막에만 체크)
            is_last_row = (idx == len(episode_df) - 1)
            
            # Goal 확인 (episode의 마지막 행동이고 type_name이 Goal이거나 result_name이 Goal인 경우)
            if is_last_row and ('Goal' in type_name or 'Goal' in result_name):
                # 해당 게임의 해당 팀 점수 증가
                game_scores[game_id][current_team] += 1
            
            # Yellow_Card 확인 (Second_Yellow_Card는 제외)
            is_yellow_card = (
                'Yellow_Card' in result_name and 
                'Second_Yellow_Card' not in result_name
            )
            
            if is_yellow_card:
                # 현재 이벤트의 플레이어가 Yellow_Card를 받았는지
                episode_df.loc[idx, 'player_yellow_card'] = 1
                # Yellow_Card를 받은 팀의 카운트 증가
                game_yellow_cards[game_id][current_team] += 1
            
            # Second_Yellow_Card 또는 Direct_Red_Card 확인 (퇴장)
            is_sendoff = (
                'Second_Yellow_Card' in result_name or 
                'Direct_Red_Card' in result_name
            )
            
            if is_sendoff:
                # 해당 게임의 해당 팀 퇴장 카운트 증가
                game_sendoffs[game_id][current_team] += 1
            
            # 해당 행의 시점에서의 점수와 카드 정보 추가
            episode_df.loc[idx, 'score'] = game_scores[game_id][current_team]
            episode_df.loc[idx, 'op_score'] = game_scores[game_id][opponent_team]
            episode_df.loc[idx, 'team_yellow_card_count'] = game_yellow_cards[game_id][current_team]
            episode_df.loc[idx, 'sendoff_count'] = game_sendoffs[game_id][current_team]
        
        # 게임별 디렉토리 생성
        game_dir = os.path.join(output_dir, str(game_id))
        os.makedirs(game_dir, exist_ok=True)
        
        # 파일명: {game_episode}.csv
        filename = f"{game_episode}.csv"
        filepath = os.path.join(game_dir, filename)
        
        # CSV 저장
        episode_df.to_csv(filepath, index=False)
        saved_count += 1
    
    print(f"\n완료! 총 {saved_count}개의 에피소드 파일 저장됨")
    print(f"저장 위치: {output_dir}/")
    
    # 샘플 확인
    print("\n=== 샘플 파일 확인 ===")
    sample_episode = df['game_episode'].iloc[0]
    sample_game_id = df['game_id'].iloc[0]
    sample_path = os.path.join(output_dir, str(sample_game_id), f"{sample_episode}.csv")
    if os.path.exists(sample_path):
        sample_df = pd.read_csv(sample_path)
        print(f"샘플 파일: {sample_path}")
        print(f"행 수: {len(sample_df)}")
        print(sample_df.head(3))
        if 'score' in sample_df.columns:
            print("\n점수 및 카드 컬럼 샘플:")
            print(sample_df[['team_id', 'result_name', 'score', 'op_score', 
                            'player_yellow_card', 'team_yellow_card_count', 'sendoff_count']].head(10))


if __name__ == "__main__":
    split_train_by_episode()
