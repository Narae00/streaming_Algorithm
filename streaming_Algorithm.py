import sys
import time
import hashlib
from collections import Counter

# ==========================================
# 1. Bloom Filter 구현 (원소 포함 여부 근사 판정)
# ==========================================
class BloomFilter:
    def __init__(self, size, hash_count):
        self.size = size
        self.hash_count = hash_count
        self.bit_array = [0] * size

    def _hashes(self, item):
        hashes = []
        for i in range(self.hash_count):
            h = int(hashlib.md5((str(item) + str(i)).encode()).hexdigest(), 16)
            hashes.append(h % self.size)
        return hashes

    def add(self, item):
        for h in self._hashes(item):
            self.bit_array[h] = 1

    def check(self, item):
        for h in self._hashes(item):
            if self.bit_array[h] == 0:
                return False
        return True

# ==========================================
# 2. Count-Min Sketch 구현 (항목별 빈도 근사 추정)
# ==========================================
class CountMinSketch:
    def __init__(self, width, depth):
        self.width = width
        self.depth = depth
        self.table = [[0] * width for _ in range(depth)]

    def _hashes(self, item):
        hashes = []
        for i in range(self.depth):
            h = int(hashlib.sha256((str(item) + str(i)).encode()).hexdigest(), 16)
            hashes.append(h % self.width)
        return hashes

    def add(self, item):
        for i, h in enumerate(self._hashes(item)):
            self.table[i][h] += 1

    def estimate(self, item):
        min_est = float('inf')
        for i, h in enumerate(self._hashes(item)):
            min_est = min(min_est, self.table[i][h])
        return min_est

# ==========================================
# 3. 실험 및 검증 파이프라인 (Streaming 시뮬레이션)
# ==========================================
def run_experiment(file_path):
    print("=== 스트리밍 알고리즘 성능 평가 시작 ===")
    
    # [가산점] 파라미터 비교 실험용 객체 생성
    bf_small = BloomFilter(size=10000, hash_count=3)
    bf_large = BloomFilter(size=100000, hash_count=7)
    
    cms_small = CountMinSketch(width=1000, depth=3)
    cms_large = CountMinSketch(width=10000, depth=5)
    
    # Ground Truth 용 자료구조 (메모리 폭발 시뮬레이션)
    gt_set = set()
    gt_counter = Counter()
    
    start_time = time.time()
    record_count = 0
    
    # 데이터를 한 번에 메모리에 올리지 않고 한 줄씩 읽음 (Streaming)
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                # MovieLens 1M ratings.dat 형식: UserID::MovieID::Rating::Timestamp
                parts = line.strip().split('::')
                if len(parts) < 2: continue
                movie_id = parts[1]
                
                # 1. Bloom Filter 업데이트 (영화 ID 스트림)
                bf_small.add(movie_id)
                bf_large.add(movie_id)
                gt_set.add(movie_id)
                
                # 2. Count-Min Sketch 업데이트 (영화별 조회 빈도)
                cms_small.add(movie_id)
                cms_large.add(movie_id)
                gt_counter[movie_id] += 1
                
                record_count += 1
                if record_count % 200000 == 0:
                    print(f"... {record_count} records processed")
    except FileNotFoundError:
        print(f"Error: {file_path} 파일을 찾을 수 없습니다. 경로를 확인해주세요.")
        return

    process_time = time.time() - start_time
    
    # ==========================================
    # 4. 결과 분석 및 출력
    # ==========================================
    print("\n[처리 시간]")
    print(f"총 처리 시간: {process_time:.2f}초")
    print(f"초당 처리량(Throughput): {record_count / process_time:.2f} records/sec")
    
    print("\n[메모리 사용량 비교]")
    print(f"Ground Truth Set: {sys.getsizeof(gt_set)} bytes")
    print(f"Bloom Filter (Small): {sys.getsizeof(bf_small.bit_array)} bytes")
    print(f"Ground Truth Counter: {sys.getsizeof(gt_counter)} bytes")
    print(f"Count-Min Sketch (Small): {sys.getsizeof(cms_small.table)} bytes")

    print("\n[정확도 및 파라미터 비교 실험]")
    # 테스트 샘플: 실제 존재하는 영화와 존재하지 않는 가상의 영화 혼합
    test_movies = list(gt_set)[:100] + ["9999991", "9999992", "9999993"]
    
    bf_small_fp, bf_large_fp = 0, 0
    cms_small_err, cms_large_err = 0, 0
    
    for tm in test_movies:
        # Bloom Filter False Positive 계산
        actual_in_set = tm in gt_set
        if not actual_in_set and bf_small.check(tm): bf_small_fp += 1
        if not actual_in_set and bf_large.check(tm): bf_large_fp += 1
            
        # Count-Min Sketch 오차 계산
        actual_count = gt_counter[tm]
        cms_small_err += abs(cms_small.estimate(tm) - actual_count)
        cms_large_err += abs(cms_large.estimate(tm) - actual_count)

    print(f"Bloom Filter FPR (Small - 비트배열 1만): {bf_small_fp / 3 * 100:.2f}%")
    print(f"Bloom Filter FPR (Large - 비트배열 10만): {bf_large_fp / 3 * 100:.2f}%")
    print(f"Count-Min Sketch 평균 오차 (Small - 1000x3): {cms_small_err / len(test_movies):.2f}")
    print(f"Count-Min Sketch 평균 오차 (Large - 10000x5): {cms_large_err / len(test_movies):.2f}")

if __name__ == "__main__":
    # MovieLens 1M 데이터셋의 경로를 지정해주세요.
    run_experiment("ratings.dat")
