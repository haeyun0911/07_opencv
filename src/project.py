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
