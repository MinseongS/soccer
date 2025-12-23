"""
전체 train.csv에서 선수/팀/시즌 수준의 통계를 계산하여 저장합니다.

중요: Data Leakage 방지를 위해 각 경기마다 "해당 경기 이전까지의" 통계만 계산합니다.
- 경기 A를 예측할 때, 경기 A 이전에 치러진 경기들의 데이터만 사용
- 이렇게 하면 미래 정보를 사용하지 않음
"""
import pandas as pd
import numpy as np
import json
from tqdm import tqdm
from collections import defaultdict


def compute_cumulative_statistics(train_csv_path='data/train.csv', 
                                   match_info_path='data/match_info.csv',
                                   output_path='data/global_stats.json'):
    """
    각 경기마다 "해당 경기 이전까지의" 누적 통계를 계산합니다.
    Data Leakage를 완전히 방지합니다.
    """
    print("데이터 로딩 중...")
    df = pd.read_csv(train_csv_path)
    match_info = pd.read_csv(match_info_path)
    
    print(f"총 이벤트 수: {len(df)}")
    print(f"선수 수: {df['player_id'].nunique()}")
    print(f"팀 수: {df['team_id'].nunique()}")
    print(f"경기 수: {df['game_id'].nunique()}")
    
    # match_info 조인
    df = df.merge(match_info[['game_id', 'game_date']], on='game_id', how='left')
    
    # 이동 거리 계산
    df['distance'] = np.sqrt((df['end_x'] - df['start_x'])**2 + (df['end_y'] - df['start_y'])**2)
    df['is_successful'] = (df['result_name'] == 'Successful').astype(int)
    
    # 경기를 날짜순으로 정렬
    games_sorted = match_info.sort_values('game_date')['game_id'].tolist()
    print(f"경기 순서 (날짜순): {len(games_sorted)}개")
    
    # ========================================
    # 누적 통계 계산
    # ========================================
    
    # 선수별 누적 데이터
    player_cumulative = defaultdict(lambda: {
        'pass_count': 0, 'pass_success': 0, 'pass_distance_sum': 0,
        'shot_count': 0, 'defensive_count': 0, 'carry_distance_sum': 0,
        'carry_count': 0, 'total_events': 0, 'start_x_sum': 0, 'start_y_sum': 0,
        'action_counts': defaultdict(int)
    })
    
    # 팀별 누적 데이터
    team_cumulative = defaultdict(lambda: {
        'pass_count': 0, 'pass_success': 0, 'pass_distance_sum': 0,
        'shot_count': 0, 'offensive_count': 0, 'defensive_count': 0,
        'total_events': 0, 'start_x_sum': 0, 'start_y_sum': 0
    })
    
    # 액션 타입별 누적 데이터
    action_cumulative = defaultdict(lambda: {
        'count': 0, 'distance_sum': 0, 'success_count': 0
    })
    
    # 구역별 누적 데이터
    zone_cumulative = defaultdict(lambda: {
        'pass_count': 0, 'pass_success': 0, 'shot_count': 0, 'shot_success': 0, 'total_events': 0
    })
    
    # 각 경기별로 "해당 경기 시점"의 통계를 저장
    game_cumulative_stats = {}
    
    offensive_types = {'Pass', 'Pass_Freekick', 'Cross', 'Shot', 'Carry'}
    defensive_types = {'Recovery', 'Interception', 'Tackle', 'Clearance', 'Block'}
    pass_types = {'Pass', 'Pass_Freekick', 'Cross'}
    
    print("\n경기별 누적 통계 계산 중...")
    for game_id in tqdm(games_sorted, desc="경기 처리"):
        # 현재 경기 "이전까지"의 통계를 스냅샷으로 저장
        # (현재 경기의 데이터는 아직 반영되지 않은 상태)
        
        # 선수 통계 스냅샷
        player_stats_snapshot = {}
        for pid, data in player_cumulative.items():
            if data['total_events'] >= 10:  # 최소 10개 이벤트 필요
                pass_success_rate = data['pass_success'] / max(data['pass_count'], 1)
                avg_pass_dist = data['pass_distance_sum'] / max(data['pass_count'], 1) / 105.0
                avg_carry_dist = data['carry_distance_sum'] / max(data['carry_count'], 1) / 105.0
                defensive_ratio = data['defensive_count'] / data['total_events']
                avg_start_x = data['start_x_sum'] / data['total_events'] / 105.0
                avg_start_y = data['start_y_sum'] / data['total_events'] / 68.0
                
                # 액션 엔트로피
                action_counts = data['action_counts']
                total_actions = sum(action_counts.values())
                if total_actions > 0:
                    probs = np.array(list(action_counts.values())) / total_actions
                    entropy = -np.sum(probs * np.log(probs + 1e-8)) / 3.0
                else:
                    entropy = 0.0
                
                player_stats_snapshot[str(pid)] = {
                    'pass_success_rate': pass_success_rate,
                    'avg_pass_distance': avg_pass_dist,
                    'shot_count': data['shot_count'] / 100.0,
                    'avg_start_x': avg_start_x,
                    'avg_start_y': avg_start_y,
                    'defensive_ratio': defensive_ratio,
                    'avg_carry_distance': avg_carry_dist,
                    'action_entropy': entropy,
                }
        
        # 팀 통계 스냅샷
        team_stats_snapshot = {}
        for tid, data in team_cumulative.items():
            if data['total_events'] >= 50:  # 최소 50개 이벤트 필요
                pass_success_rate = data['pass_success'] / max(data['pass_count'], 1)
                avg_pass_dist = data['pass_distance_sum'] / max(data['pass_count'], 1) / 105.0
                offensive_ratio = data['offensive_count'] / data['total_events']
                defensive_ratio = data['defensive_count'] / data['total_events']
                shots_per_100 = (data['shot_count'] / data['total_events']) * 100 / 10.0
                avg_x = data['start_x_sum'] / data['total_events'] / 105.0
                avg_y = data['start_y_sum'] / data['total_events'] / 68.0
                
                team_stats_snapshot[str(tid)] = {
                    'pass_success_rate': pass_success_rate,
                    'avg_pass_distance': avg_pass_dist,
                    'avg_x': avg_x,
                    'avg_y': avg_y,
                    'offensive_ratio': offensive_ratio,
                    'defensive_ratio': defensive_ratio,
                    'shots_per_100_events': shots_per_100,
                }
        
        # 액션 통계 스냅샷
        action_stats_snapshot = {}
        for action_type, data in action_cumulative.items():
            if data['count'] >= 10:
                action_stats_snapshot[action_type] = {
                    'avg_distance': data['distance_sum'] / data['count'] / 105.0,
                    'success_rate': data['success_count'] / data['count'],
                    'frequency': data['count'] / max(sum(d['count'] for d in action_cumulative.values()), 1),
                }
        
        # 구역 통계 스냅샷
        zone_stats_snapshot = {}
        for zone_key, data in zone_cumulative.items():
            if data['total_events'] >= 10:
                zone_stats_snapshot[zone_key] = {
                    'pass_success_rate': data['pass_success'] / max(data['pass_count'], 1),
                    'shot_success_rate': data['shot_success'] / max(data['shot_count'], 1),
                    'event_density': data['total_events'] / max(sum(d['total_events'] for d in zone_cumulative.values()), 1),
                }
        
        # 현재 경기에서 사용할 통계 저장
        game_cumulative_stats[str(game_id)] = {
            'player_stats': player_stats_snapshot,
            'team_stats': team_stats_snapshot,
            'action_stats': action_stats_snapshot,
            'zone_stats': zone_stats_snapshot,
        }
        
        # 현재 경기 데이터로 누적 통계 업데이트
        game_events = df[df['game_id'] == game_id]
        
        for _, event in game_events.iterrows():
            player_id = event['player_id']
            team_id = event['team_id']
            type_name = event['type_name']
            distance = event['distance']
            is_successful = event['is_successful']
            start_x = event['start_x']
            start_y = event['start_y']
            
            # 구역 계산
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
            
            zone_key = f"{gx}_{gy}"
            
            # 선수 누적 업데이트
            player_cumulative[player_id]['total_events'] += 1
            player_cumulative[player_id]['start_x_sum'] += start_x
            player_cumulative[player_id]['start_y_sum'] += start_y
            player_cumulative[player_id]['action_counts'][type_name] += 1
            
            if type_name in pass_types:
                player_cumulative[player_id]['pass_count'] += 1
                player_cumulative[player_id]['pass_success'] += is_successful
                player_cumulative[player_id]['pass_distance_sum'] += distance
            
            if type_name == 'Shot':
                player_cumulative[player_id]['shot_count'] += 1
            
            if type_name in defensive_types:
                player_cumulative[player_id]['defensive_count'] += 1
            
            if type_name == 'Carry':
                player_cumulative[player_id]['carry_count'] += 1
                player_cumulative[player_id]['carry_distance_sum'] += distance
            
            # 팀 누적 업데이트
            team_cumulative[team_id]['total_events'] += 1
            team_cumulative[team_id]['start_x_sum'] += start_x
            team_cumulative[team_id]['start_y_sum'] += start_y
            
            if type_name in pass_types:
                team_cumulative[team_id]['pass_count'] += 1
                team_cumulative[team_id]['pass_success'] += is_successful
                team_cumulative[team_id]['pass_distance_sum'] += distance
            
            if type_name == 'Shot':
                team_cumulative[team_id]['shot_count'] += 1
            
            if type_name in offensive_types:
                team_cumulative[team_id]['offensive_count'] += 1
            
            if type_name in defensive_types:
                team_cumulative[team_id]['defensive_count'] += 1
            
            # 액션 누적 업데이트
            action_cumulative[type_name]['count'] += 1
            action_cumulative[type_name]['distance_sum'] += distance
            action_cumulative[type_name]['success_count'] += is_successful
            
            # 구역 누적 업데이트
            zone_cumulative[zone_key]['total_events'] += 1
            if type_name in pass_types:
                zone_cumulative[zone_key]['pass_count'] += 1
                zone_cumulative[zone_key]['pass_success'] += is_successful
            if type_name == 'Shot':
                zone_cumulative[zone_key]['shot_count'] += 1
                zone_cumulative[zone_key]['shot_success'] += is_successful
    
    # ========================================
    # 에피소드/경기/시즌 통계 계산
    # ========================================
    print("\n에피소드/경기/시즌 통계 계산 중...")
    
    # 1. 에피소드 통계: 각 에피소드 내에서만
    episode_stats_dict = {}  # game_episode -> [event_idx -> stats]
    
    # 2. 경기 통계: 각 경기 전체에서 누적
    game_stats_dict = {}  # game_id -> [event_idx -> stats] (경기 내 모든 이벤트 순서대로)
    
    pass_types = {'Pass', 'Pass_Freekick', 'Cross'}
    
    for game_id in tqdm(games_sorted, desc="경기 처리"):
        game_events = df[df['game_id'] == game_id].sort_values('time_seconds')
        
        # 경기 전체 카운터 (경기 내 모든 에피소드 누적)
        game_player_event_count = {}
        game_player_pass_count = {}
        game_player_pass_success_count = {}
        game_player_shot_count = {}
        game_team_event_count = {}
        game_team_shot_count = {}
        
        game_all_events = []  # 경기 내 모든 이벤트를 순서대로 저장
        
        # game_episode별로 그룹화
        for game_episode, episode_events in game_events.groupby('game_episode'):
            episode_events = episode_events.sort_values('time_seconds').reset_index(drop=True)
            
            # 에피소드 내 카운터 (에피소드마다 초기화)
            episode_player_event_count = {}
            episode_player_pass_count = {}
            episode_player_pass_success_count = {}
            episode_player_shot_count = {}
            episode_team_event_count = {}
            episode_team_shot_count = {}
            
            episode_stats = []
            
            for i, (_, event) in enumerate(episode_events.iterrows()):
                pid = int(event['player_id'])
                tid = int(event['team_id'])
                type_name = event['type_name']
                result_name = event.get('result_name', '')
                is_successful = (result_name == 'Successful')
                
                # ========== 에피소드 통계 (에피소드 내에서만) ==========
                if i > 0:
                    ep_p_events = episode_player_event_count.get(pid, 0)
                    ep_p_pass = episode_player_pass_count.get(pid, 0)
                    ep_p_pass_success = episode_player_pass_success_count.get(pid, 0)
                    ep_p_shots = episode_player_shot_count.get(pid, 0)
                    
                    ep_total_events = sum(episode_team_event_count.values())
                    ep_t_events = episode_team_event_count.get(tid, 0)
                    ep_t_shots = episode_team_shot_count.get(tid, 0)
                    
                    episode_stats.append({
                        'player_episode_events': ep_p_events / 50.0,
                        'player_episode_pass_success': ep_p_pass_success / max(ep_p_pass, 1),
                        'player_episode_shots': ep_p_shots / 5.0,
                        'team_episode_possession': ep_t_events / max(ep_total_events, 1),
                        'team_episode_shots': ep_t_shots / 10.0,
                    })
                else:
                    episode_stats.append({
                        'player_episode_events': 0.0,
                        'player_episode_pass_success': 0.5,
                        'player_episode_shots': 0.0,
                        'team_episode_possession': 0.5,
                        'team_episode_shots': 0.0,
                    })
                
                # ========== 경기 통계 (경기 전체에서 누적) ==========
                game_event_idx = len(game_all_events)
                
                if game_event_idx > 0:
                    gm_p_events = game_player_event_count.get(pid, 0)
                    gm_p_pass = game_player_pass_count.get(pid, 0)
                    gm_p_pass_success = game_player_pass_success_count.get(pid, 0)
                    gm_p_shots = game_player_shot_count.get(pid, 0)
                    
                    gm_total_events = sum(game_team_event_count.values())
                    gm_t_events = game_team_event_count.get(tid, 0)
                    gm_t_shots = game_team_shot_count.get(tid, 0)
                    
                    game_all_events.append({
                        'game_episode': str(game_episode),  # 문자열로 변환하여 일관성 유지
                        'event_idx_in_episode': i,
                        'player_game_events': gm_p_events / 50.0,
                        'player_game_pass_success': gm_p_pass_success / max(gm_p_pass, 1),
                        'player_game_shots': gm_p_shots / 5.0,
                        'team_game_possession': gm_t_events / max(gm_total_events, 1),
                        'team_game_shots': gm_t_shots / 10.0,
                    })
                else:
                    game_all_events.append({
                        'game_episode': str(game_episode),  # 문자열로 변환하여 일관성 유지
                        'event_idx_in_episode': i,
                        'player_game_events': 0.0,
                        'player_game_pass_success': 0.5,
                        'player_game_shots': 0.0,
                        'team_game_possession': 0.5,
                        'team_game_shots': 0.0,
                    })
                
                # ========== 카운터 업데이트 ==========
                # 에피소드 카운터
                episode_player_event_count[pid] = episode_player_event_count.get(pid, 0) + 1
                episode_team_event_count[tid] = episode_team_event_count.get(tid, 0) + 1
                
                if type_name in pass_types:
                    episode_player_pass_count[pid] = episode_player_pass_count.get(pid, 0) + 1
                    if is_successful:
                        episode_player_pass_success_count[pid] = episode_player_pass_success_count.get(pid, 0) + 1
                
                if type_name == 'Shot':
                    episode_player_shot_count[pid] = episode_player_shot_count.get(pid, 0) + 1
                    episode_team_shot_count[tid] = episode_team_shot_count.get(tid, 0) + 1
                
                # 경기 카운터 (경기 전체에서 누적)
                game_player_event_count[pid] = game_player_event_count.get(pid, 0) + 1
                game_team_event_count[tid] = game_team_event_count.get(tid, 0) + 1
                
                if type_name in pass_types:
                    game_player_pass_count[pid] = game_player_pass_count.get(pid, 0) + 1
                    if is_successful:
                        game_player_pass_success_count[pid] = game_player_pass_success_count.get(pid, 0) + 1
                
                if type_name == 'Shot':
                    game_player_shot_count[pid] = game_player_shot_count.get(pid, 0) + 1
                    game_team_shot_count[tid] = game_team_shot_count.get(tid, 0) + 1
            
            episode_stats_dict[str(game_episode)] = episode_stats
        
        # 경기 통계 저장 (game_id -> [event_stats])
        game_stats_dict[str(game_id)] = game_all_events
    
    # ========================================
    # 저장
    # ========================================
    print(f"\n통계 저장 중: {output_path}")
    
    # 통계 저장
    stats = {
        'game_cumulative_stats': game_cumulative_stats,  # 시즌 통계 (경기 이전까지의 누적)
        'episode_stats': episode_stats_dict,  # 에피소드 통계 (에피소드 내에서만)
        'game_stats': game_stats_dict,  # 경기 통계 (경기 전체에서 누적)
        'is_cumulative': True,  # 누적 통계임을 표시
    }
    
    with open(output_path, 'w') as f:
        json.dump(stats, f)
    
    # 통계 요약
    non_empty_player = sum(1 for g in game_cumulative_stats.values() if len(g['player_stats']) > 0)
    non_empty_team = sum(1 for g in game_cumulative_stats.values() if len(g['team_stats']) > 0)
    
    print("완료!")
    print(f"- 총 경기 수: {len(game_cumulative_stats)}")
    print(f"- 선수 통계 있는 경기: {non_empty_player}개")
    print(f"- 팀 통계 있는 경기: {non_empty_team}개")
    print("\n※ 각 경기마다 '해당 경기 이전까지의' 누적 통계만 사용됩니다.")
    print("※ 첫 번째 경기는 이전 데이터가 없으므로 통계가 비어 있습니다.")
    
    return stats


if __name__ == "__main__":
    compute_cumulative_statistics()
