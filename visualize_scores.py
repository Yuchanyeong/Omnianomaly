#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pickle
import numpy as np
import matplotlib.pyplot as plt
import os

def load_score_file(file_path):
    """pkl 파일에서 score 데이터 로드"""
    try:
        with open(file_path, 'rb') as f:
            scores = pickle.load(f)
        print(f"✅ Score 파일 로드 성공: {file_path}")
        print(f"   데이터 shape: {scores.shape}")
        print(f"   데이터 타입: {type(scores)}")
        print(f"   값 범위: {np.min(scores):.4f} ~ {np.max(scores):.4f}")
        return scores
    except Exception as e:
        print(f"❌ 파일 로드 실패: {e}")
        return None

def visualize_anomaly_scores(train_scores, test_scores=None, save_dir='result'):
    """Anomaly scores 시각화 (음수 범위에 집중)"""
    
    # 결과 디렉토리 생성
    os.makedirs(save_dir, exist_ok=True)
    
    # 음수 값만 필터링
    train_scores_negative = train_scores[train_scores < 0]
    print(f"📊 Training scores 중 음수: {len(train_scores_negative)}/{len(train_scores)} ({len(train_scores_negative)/len(train_scores)*100:.1f}%)")
    
    # Figure 1: Training Scores (음수만) 시계열 플롯
    plt.figure(figsize=(15, 6))
    plt.subplot(1, 2, 1)
    
    # 음수 값들과 해당 인덱스 찾기
    negative_indices = np.where(train_scores < 0)[0]
    plt.plot(negative_indices, train_scores_negative, color='blue', linewidth=1, alpha=0.8)
    plt.title('Training Anomaly Scores (Negative Values Only)', fontsize=14, fontweight='bold')
    plt.xlabel('Time Steps', fontsize=12)
    plt.ylabel('Anomaly Score', fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # Figure 1: Training Scores (음수만) 히스토그램
    plt.subplot(1, 2, 2)
    if len(train_scores_negative) > 0:
        plt.hist(train_scores_negative, bins=50, alpha=0.7, color='blue', edgecolor='black')
        plt.title('Training Anomaly Scores Distribution (Negative)', fontsize=14, fontweight='bold')
        plt.xlabel('Anomaly Score', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.grid(True, alpha=0.3)
    else:
        plt.text(0.5, 0.5, 'No negative values', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('No Negative Training Scores', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/train_scores_negative_only.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Training scores (음수만) 시각화 저장: {save_dir}/train_scores_negative_only.png")
    
    # Figure 2: Test Scores 비교 (음수만, 있는 경우)
    if test_scores is not None:
        test_scores_negative = test_scores[test_scores < 0]
        print(f"📊 Test scores 중 음수: {len(test_scores_negative)}/{len(test_scores)} ({len(test_scores_negative)/len(test_scores)*100:.1f}%)")
        
        plt.figure(figsize=(15, 10))
        
        # 음수 Training scores 시계열
        plt.subplot(2, 2, 1)
        if len(train_scores_negative) > 0:
            plt.plot(negative_indices, train_scores_negative, color='blue', linewidth=1, alpha=0.7, label='Training (Negative)')
            plt.title('Training Anomaly Scores (Negative Only)', fontsize=14, fontweight='bold')
            plt.xlabel('Time Steps', fontsize=12)
            plt.ylabel('Anomaly Score', fontsize=12)
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        # 음수 Test scores 시계열
        plt.subplot(2, 2, 2)
        if len(test_scores_negative) > 0:
            test_negative_indices = np.where(test_scores < 0)[0]
            plt.plot(test_negative_indices, test_scores_negative, color='red', linewidth=1, alpha=0.7, label='Test (Negative)')
            plt.title('Test Anomaly Scores (Negative Only)', fontsize=14, fontweight='bold')
            plt.xlabel('Time Steps', fontsize=12)
            plt.ylabel('Anomaly Score', fontsize=12)
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        # 히스토그램 비교 (음수만)
        plt.subplot(2, 2, 3)
        if len(train_scores_negative) > 0:
            plt.hist(train_scores_negative, bins=50, alpha=0.7, color='blue', label='Training (Negative)', density=True)
        if len(test_scores_negative) > 0:
            plt.hist(test_scores_negative, bins=50, alpha=0.7, color='red', label='Test (Negative)', density=True)
        plt.title('Negative Score Distributions Comparison', fontsize=14, fontweight='bold')
        plt.xlabel('Anomaly Score', fontsize=12)
        plt.ylabel('Density', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Box plot 비교 (음수만)
        plt.subplot(2, 2, 4)
        negative_data = []
        labels = []
        if len(train_scores_negative) > 0:
            negative_data.append(train_scores_negative)
            labels.append('Training (Negative)')
        if len(test_scores_negative) > 0:
            negative_data.append(test_scores_negative)
            labels.append('Test (Negative)')
        
        if negative_data:
            plt.boxplot(negative_data, labels=labels)
            plt.title('Negative Score Box Plot Comparison', fontsize=14, fontweight='bold')
            plt.ylabel('Anomaly Score', fontsize=12)
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/train_test_scores_negative_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ Train vs Test scores (음수만) 비교 저장: {save_dir}/train_test_scores_negative_comparison.png")
    
    # 통계 정보 출력 (음수만)
    if len(train_scores_negative) > 0:
        print(f"\n📊 Training Scores (음수만) 통계:")
        print(f"   개수: {len(train_scores_negative)}")
        print(f"   평균: {np.mean(train_scores_negative):.4f}")
        print(f"   표준편차: {np.std(train_scores_negative):.4f}")
        print(f"   최솟값: {np.min(train_scores_negative):.4f}")
        print(f"   최댓값: {np.max(train_scores_negative):.4f}")
        print(f"   중앙값: {np.median(train_scores_negative):.4f}")
    
    if test_scores is not None and len(test_scores_negative) > 0:
        print(f"\n📊 Test Scores (음수만) 통계:")
        print(f"   개수: {len(test_scores_negative)}")
        print(f"   평균: {np.mean(test_scores_negative):.4f}")
        print(f"   표준편차: {np.std(test_scores_negative):.4f}")
        print(f"   최솟값: {np.min(test_scores_negative):.4f}")
        print(f"   최댓값: {np.max(test_scores_negative):.4f}")
        print(f"   중앙값: {np.median(test_scores_negative):.4f}")

def visualize_score_segments(scores, segment_size=1000, save_dir='result'):
    """Score를 구간별로 나누어 시각화 (긴 시계열용)"""
    
    n_segments = len(scores) // segment_size + (1 if len(scores) % segment_size > 0 else 0)
    
    if n_segments <= 1:
        # 구간이 하나면 전체 플롯
        plt.figure(figsize=(15, 6))
        plt.plot(scores, color='blue', linewidth=1)
        plt.title('Anomaly Scores - Full Time Series', fontsize=14, fontweight='bold')
        plt.xlabel('Time Steps', fontsize=12)
        plt.ylabel('Anomaly Score', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'{save_dir}/scores_full_timeseries.png', dpi=300, bbox_inches='tight')
        plt.close()
        return
    
    # 구간별 플롯
    fig, axes = plt.subplots(n_segments, 1, figsize=(15, 4*n_segments))
    if n_segments == 1:
        axes = [axes]
    
    for i in range(n_segments):
        start_idx = i * segment_size
        end_idx = min((i + 1) * segment_size, len(scores))
        segment_scores = scores[start_idx:end_idx]
        segment_indices = np.arange(start_idx, end_idx)
        
        axes[i].plot(segment_indices, segment_scores, color='blue', linewidth=1)
        axes[i].set_title(f'Segment {i+1}: Steps {start_idx}-{end_idx}', fontsize=12, fontweight='bold')
        axes[i].set_xlabel('Time Steps', fontsize=10)
        axes[i].set_ylabel('Anomaly Score', fontsize=10)
        axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/scores_segmented_timeseries.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 구간별 scores 시각화 저장: {save_dir}/scores_segmented_timeseries.png")

def main():
    """메인 함수"""
    # 파일 경로 설정
    train_score_path = 'result/train_score.pkl'
    test_score_path = 'result/test_score.pkl'
    
    # Training scores 로드
    print("🔍 Training scores 로드 중...")
    train_scores = load_score_file(train_score_path)
    
    if train_scores is None:
        print("❌ Training scores 로드 실패")
        return
    
    # Test scores 로드 (선택적)
    print("\n🔍 Test scores 로드 중...")
    test_scores = load_score_file(test_score_path)
    
    # 시각화 실행
    print("\n🎨 Anomaly scores 시각화 중...")
    visualize_anomaly_scores(train_scores, test_scores)
    
    # 구간별 시각화 (데이터가 긴 경우)
    if len(train_scores) > 2000:
        print("\n🎨 구간별 시각화 중...")
        visualize_score_segments(train_scores, segment_size=1000)
    
    print("\n✅ 모든 시각화 완료!")

if __name__ == '__main__':
    main()
