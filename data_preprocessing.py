import pandas as pd
import numpy as np
from tqdm import tqdm
import os

def split_train_by_episode(train_csv_path='data/train.csv', output_dir='data/train'):
    """
    train.csv를 test와 동일한 구조로 에피소드별로 나눕니다.
    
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
    
    # game_episode별로 그룹화
    grouped = df.groupby('game_episode')
    
    saved_count = 0
    
    for game_episode, episode_df in tqdm(grouped, desc="에피소드 분리 중"):
        # game_id 추출 (에피소드명에서 추출: game_episode = "{game_id}_{episode_id}")
        game_id = episode_df['game_id'].iloc[0]
        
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


if __name__ == "__main__":
    split_train_by_episode()
