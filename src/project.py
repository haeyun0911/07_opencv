import numpy as np
import cv2
import matplotlib.pyplot as plt

K = 8
img = cv2.imread('../img/load_line.jpg')
height, width, _ = img.shape

print("원본 크기:", img.shape)

# 절반 크기로 줄이기
img2 = cv2.resize(img, (int(width * 0.5), int(height * 0.5)))
print("축소 크기:", img2.shape)

# K-means 데이터 준비 (img2 사용)
data = img2.reshape((-1, 3)).astype(np.float32)

# 반복 중지 조건
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)

# 평균 클러스터링 적용
ret, label, center = cv2.kmeans(data, K, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

# 중심값을 정수형으로 변환
center = np.uint8(center)
print("중심 색상값:", center)

counts = np.bincount(label.flatten())
ratios = counts/counts.sum()*100

print("대표 색상(BGR)및 비율:")
for i, (color, ratio) in enumerate(zip(center, ratios)):
    print(f"Cluster {i}: Color={tuple(color)}, Ratio={ratio:.2f}%")

# Matplotlib 막대그래프 시각화
colors_rgb = [color[::-1] / 255 for color in center]  # BGR → RGB, 0~1 범위
plt.figure(figsize=(8, 4))
bars = plt.bar(range(K), ratios, color=colors_rgb)
plt.xticks(range(K), [f"C{i}" for i in range(K)])
plt.ylabel("Percentage (%)")
plt.title("Color Distribution")

for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, height, f'{height:.2f}%', ha='center', va='bottom')
plt.show()

# 각 레이블에 해당하는 중심값으로 픽셀 값 선택
res = center[label.flatten()]
res = res.reshape(img2.shape)


# 결과 병합
merged = np.hstack((img2, res))

# 창 크기 절반으로 줄이기
cv2.namedWindow('Kmeans color', cv2.WINDOW_NORMAL)
cv2.imshow('Kmeans color', merged)
cv2.resizeWindow('Kmeans color', merged.shape[1] // 2, merged.shape[0] // 2)

cv2.waitKey(0)
cv2.destroyAllWindows()
