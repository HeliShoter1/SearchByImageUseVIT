import cv2
import numpy as np
from skimage import feature, measure, filters, morphology, segmentation
from sklearn.preprocessing import StandardScaler
import chromadb
from sklearn.preprocessing import normalize
from scipy import ndimage
from pathlib import Path


client_hand = chromadb.PersistentClient(path="./chroma_db_hand")
collection_hand = client_hand.get_or_create_collection("images_handmade", metadata={"hnsw:space": "l2"})

def extract_flower_features(image_path, target_size=(256, 256)):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Không thể đọc ảnh từ {image_path}")

    image = cv2.resize(image, target_size)

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)        
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    features = []

    # Các đặc trưng màu sắc
    features.extend(extract_color_features_vector(rgb, hsv, lab))

    # Đặc trưng kết cấu
    features.extend(extract_texture_features_vector(gray))

    # Đặc trưng hình dạng
    features.extend(extract_shape_features_vector(gray))

    # Đặc trưng HOG
    features.extend(extract_hog_features_vector(gray))

    # Đặc trưng mới bổ sung
    features.extend(extract_advanced_features(rgb, gray))

    # Đặc trưng CNN-based (đơn giản)
    features.extend(extract_cnn_like_features(rgb))

    return np.array(features)


def extract_color_features_vector(rgb, hsv, lab):
    color_features = []


    for channel in [rgb, hsv, lab]:
        for j in range(3):
            hist = cv2.calcHist([channel], [j], None, [32], [0, 256])
            hist = cv2.normalize(hist, hist).flatten()
            color_features.extend(hist)


    color_features.extend(np.mean(rgb, axis=(0, 1)))
    color_features.extend(np.std(rgb, axis=(0, 1)))
    color_features.extend(np.mean(hsv, axis=(0, 1)))
    color_features.extend(np.std(hsv, axis=(0, 1)))

    color_features.extend(np.median(rgb, axis=(0, 1)))
    color_features.extend(np.median(hsv, axis=(0, 1)))

    color_features.extend(calculate_color_contrast(rgb))

    color_features.extend(extract_dominant_colors(rgb))

    return color_features

def extract_texture_features_vector(gray):
    texture_features = []

    glcm = feature.graycomatrix(gray, [1, 3, 5], [0, np.pi/4, np.pi/2, 3*np.pi/4],
                               symmetric=True, normed=True)

    contrast = np.mean(feature.graycoprops(glcm, 'contrast'))
    dissimilarity = np.mean(feature.graycoprops(glcm, 'dissimilarity'))
    homogeneity = np.mean(feature.graycoprops(glcm, 'homogeneity'))
    energy = np.mean(feature.graycoprops(glcm, 'energy'))
    correlation = np.mean(feature.graycoprops(glcm, 'correlation'))
    asm = np.mean(feature.graycoprops(glcm, 'ASM'))

    texture_features.extend([contrast, dissimilarity, homogeneity, energy, correlation, asm])

    lbp = feature.local_binary_pattern(gray, 24, 3, method='uniform')
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=26, range=(0, 25))
    lbp_hist = lbp_hist.astype('float')
    lbp_hist /= (lbp_hist.sum() + 1e-7)
    texture_features.extend(lbp_hist)

    texture_features.extend(extract_gabor_features(gray))

    texture_features.extend(extract_laws_texture(gray))

    return texture_features

def extract_shape_features_vector(gray):
    shape_features = []

    edges = filters.sobel(gray)
    thresh = filters.threshold_otsu(gray)
    binary = gray > thresh

    binary = morphology.remove_small_objects(binary, min_size=50)
    binary = morphology.remove_small_holes(binary, area_threshold=50)

    contours = measure.find_contours(binary, 0.8)

    contour_area = 0
    contour_perimeter = 0
    hu_moments = np.zeros(7)
    eccentricity = 0
    solidity = 0
    extent = 0
    orientation = 0
    compactness = 0

    if len(contours) > 0:
        main_contour = max(contours, key=len)

        contour_area = cv2.contourArea(main_contour.astype(np.float32))
        contour_perimeter = cv2.arcLength(main_contour.astype(np.float32), True)

        if contour_perimeter > 0:
            compactness = (4 * np.pi * contour_area) / (contour_perimeter ** 2)

        hu_moments = cv2.HuMoments(cv2.moments(main_contour.astype(np.float32))).flatten()

    regions = measure.regionprops(measure.label(binary))
    if regions:
        region = max(regions, key=lambda x: x.area)
        eccentricity = region.eccentricity
        solidity = region.solidity
        extent = region.extent
        orientation = region.orientation

    shape_features.extend([contour_area, contour_perimeter, compactness])
    shape_features.extend(hu_moments)
    shape_features.extend([eccentricity, solidity, extent, orientation])

    shape_features.extend(extract_fourier_descriptors(binary))

    return shape_features

def extract_hog_features_vector(gray, pixels_per_cell=(16, 16), cells_per_block=(2, 2)):
    gray_small = cv2.resize(gray, (128, 128))

    hog_desc = feature.hog(gray_small,
                          orientations=9,
                          pixels_per_cell=pixels_per_cell,
                          cells_per_block=cells_per_block,
                          transform_sqrt=True,
                          block_norm='L2-Hys',
                          visualize=False,
                          feature_vector=True)

    return hog_desc

def extract_advanced_features(rgb, gray):
    """Trích xuất các đặc trưng nâng cao"""
    advanced_features = []

    advanced_features.extend(extract_edge_features(gray))

    advanced_features.extend(extract_blob_features(gray))

    advanced_features.extend(extract_wavelet_features(gray))

    advanced_features.extend(extract_segmentation_features(rgb))

    return advanced_features

def extract_cnn_like_features(rgb):
    """Trích xuất đặc trưng giống CNN (đơn giản)"""
    cnn_features = []

    kernels = [
        np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]]),
        np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]]),
        np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]]) / 9.0
    ]

    for kernel in kernels:
        filtered = cv2.filter2D(rgb, -1, kernel)
        cnn_features.extend([np.mean(filtered), np.std(filtered)])

    cnn_features.extend(extract_pyramid_features(rgb))

    return cnn_features

def extract_edge_features(gray):
    """Trích xuất đặc trưng từ cạnh"""
    edges_canny = feature.canny(gray, sigma=2)
    edges_sobel = filters.sobel(gray)

    edge_features = [
        np.mean(edges_canny),
        np.std(edges_canny),
        np.sum(edges_canny),
        np.mean(edges_sobel),
        np.std(edges_sobel)
    ]

    return edge_features

def extract_blob_features(gray):
    """Trích xuất đặc trưng blob"""
    blobs_dog = feature.blob_dog(gray, max_sigma=30, threshold=0.1)
    blobs_log = feature.blob_log(gray, max_sigma=30, num_sigma=10, threshold=0.1)

    blob_features = [
        len(blobs_dog),
        len(blobs_log),
        np.mean(blobs_dog[:, 2]) if len(blobs_dog) > 0 else 0,
        np.mean(blobs_log[:, 2]) if len(blobs_log) > 0 else 0
    ]

    return blob_features

def extract_gabor_features(gray):
    """Trích xuất đặc trưng Gabor"""
    gabor_features = []
    frequencies = [0.1, 0.3, 0.5]
    thetas = [0, np.pi/4, np.pi/2, 3*np.pi/4]

    for freq in frequencies:
        for theta in thetas:
            gabor_filter = filters.gabor_kernel(frequency=freq, theta=theta)
            filtered = ndimage.convolve(gray, gabor_filter.real)
            gabor_features.extend([np.mean(filtered), np.std(filtered)])

    return gabor_features

def extract_wavelet_features(gray):
    """Trích xuất đặc trưng wavelet đơn giản"""
    from scipy import ndimage

    blurred = ndimage.gaussian_filter(gray, sigma=1)
    high_freq = gray - blurred

    wavelet_features = [
        np.mean(blurred),
        np.std(blurred),
        np.mean(high_freq),
        np.std(high_freq),
        np.mean(np.abs(high_freq))
    ]

    return wavelet_features

def extract_segmentation_features(rgb):
    """Trích xuất đặc trưng từ phân đoạn"""
    try:
        segments = segmentation.slic(rgb, n_segments=10, compactness=10)
        region_count = len(np.unique(segments))

        segmentation_features = [
            region_count,
            np.mean(segments),
            np.std(segments)
        ]
    except:
        segmentation_features = [0, 0, 0]

    return segmentation_features

def extract_fourier_descriptors(binary_image):
    """Trích xuất Fourier descriptors"""
    contours = measure.find_contours(binary_image, 0.8)

    if len(contours) == 0:
        return [0] * 10

    main_contour = max(contours, key=len)
    complex_contour = main_contour[:, 0] + 1j * main_contour[:, 1]

    fd = np.fft.fft(complex_contour)
    fourier_descriptors = np.abs(fd[1:11])

    if len(fourier_descriptors) < 10:
        fourier_descriptors = np.pad(fourier_descriptors, (0, 10 - len(fourier_descriptors)))

    return fourier_descriptors

def extract_pyramid_features(rgb):
    """Trích xuất đặc trưng từ image pyramid"""
    pyramid_features = []
    current = rgb

    for i in range(3):
        pyramid_features.extend([np.mean(current), np.std(current)])
        current = cv2.pyrDown(current)

    return pyramid_features

def extract_dominant_colors(rgb, n_colors=5):
    """Trích xuất dominant colors sử dụng K-means đơn giản"""
    try:
        pixels = rgb.reshape(-1, 3)
        sample_size = min(1000, len(pixels))
        indices = np.random.choice(len(pixels), sample_size, replace=False)
        sample_pixels = pixels[indices]

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, labels, centers = cv2.kmeans(sample_pixels.astype(np.float32), n_colors, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

        dominant_colors = centers.flatten()
    except:
        dominant_colors = [0] * (n_colors * 3)

    return dominant_colors.tolist()

def calculate_color_contrast(rgb):
    """Tính độ tương phản màu sắc"""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    L = lab[:, :, 0]

    contrast = np.std(L)
    return [contrast]

def extract_laws_texture(gray):
    """Trích xuất Laws texture features"""
    L5 = np.array([1, 4, 6, 4, 1])
    E5 = np.array([-1, -2, 0, 2, 1])
    S5 = np.array([-1, 0, 2, 0, -1])

    filters = []
    for kernel1 in [L5, E5, S5]:
        for kernel2 in [L5, E5, S5]:
            if not (kernel1 is L5 and kernel2 is L5):
                filters.append(np.outer(kernel1, kernel2))

    laws_features = []
    for law_filter in filters:
        filtered = ndimage.convolve(gray, law_filter)
        laws_features.extend([np.mean(filtered), np.std(filtered), np.mean(np.abs(filtered))])

    return laws_features

def extract_features_for_comparison(image_path):
    features = extract_flower_features(image_path)

    print(f"Tổng số đặc trưng: {len(features)}")
    print(f"Shape vector đặc trưng: {features.shape}")
    print(f"Min: {np.min(features):.4f}, Max: {np.max(features):.4f}")
    print(f"Mean: {np.mean(features):.4f}, Std: {np.std(features):.4f}")

    return features

def add_feature_image_hand(path_image):
    embedding = extract_features_for_comparison(path_image)
    embedding = normalize([embedding])[0]
    collection_hand.add(
        ids=[str(path_image)],
        embeddings=[embedding],
        metadatas=[{"url": str(path_image)}],
    )
    return embedding

def searchByImage_hand(path_image):
    embedding = extract_features_for_comparison(path_image)
    embedding = normalize([embedding])[0]
    results = collection_hand.query(
        query_embeddings=[embedding],
        n_results=4,
         include=["distances", "metadatas"]
    )
    return results

def normalize_features(features_list):
    """Chuẩn hóa danh sách các feature vectors"""
    scaler = StandardScaler()
    return scaler.fit_transform(features_list) 

