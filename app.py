import streamlit as st
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from scipy import ndimage
import time

# ==========================================
# CONFIG
# ==========================================
st.set_page_config(
    page_title="Edge Detection Comparison",
    page_icon="🖼️",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================
st.markdown("""
<style>
.main {
    background-color: #0f1117;
}

h1, h2, h3 {
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #161a28;
}

.stMetric {
    background-color: #1e2333;
    padding: 10px;
    border-radius: 10px;
}

img {
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# HEADER
# ==========================================
st.title("🖼️ Edge Detection Algorithms Comparison")
st.markdown("""
Perbandingan performa **Sobel**, **Prewitt**, dan **Canny**
pada citra yang memiliki noise.
""")

# ==========================================
# SIDEBAR
# ==========================================
st.sidebar.title("⚙️ Pengaturan")

noise_level = st.sidebar.slider(
    "Intensitas Noise (%)",
    0, 100, 20
)

blur_kernel = st.sidebar.slider(
    "Gaussian Blur Kernel",
    1, 15, 5, step=2
)

uploaded_file = st.sidebar.file_uploader(
    "📤 Upload Gambar",
    type=["jpg", "jpeg", "png"]
)

# ==========================================
# NOISE FUNCTION
# ==========================================
def add_salt_pepper_noise(image, amount=0.02):

    noisy = image.copy()

    num_salt = np.ceil(amount * image.size * 0.5)

    coords = [
        np.random.randint(0, i - 1, int(num_salt))
        for i in image.shape[:2]
    ]

    noisy[coords[0], coords[1]] = 255

    num_pepper = np.ceil(amount * image.size * 0.5)

    coords = [
        np.random.randint(0, i - 1, int(num_pepper))
        for i in image.shape[:2]
    ]

    noisy[coords[0], coords[1]] = 0

    return noisy

# ==========================================
# PREWITT FUNCTION
# ==========================================
def prewitt_edge(img):

    kernelx = np.array([
        [1, 0, -1],
        [1, 0, -1],
        [1, 0, -1]
    ], dtype=np.float32)

    kernely = np.array([
        [1, 1, 1],
        [0, 0, 0],
        [-1, -1, -1]
    ], dtype=np.float32)

    x = ndimage.convolve(
        img.astype(np.float32),
        kernelx
    )

    y = ndimage.convolve(
        img.astype(np.float32),
        kernely
    )

    result = np.sqrt(x**2 + y**2)

    # normalisasi pixel
    result = np.clip(result, 0, 255)

    return result.astype(np.uint8)

# ==========================================
# MAIN PROCESS
# ==========================================
if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    image = np.array(image)

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Tambah noise
    noise_amount = noise_level / 100
    noisy_image = add_salt_pepper_noise(gray, noise_amount)

    # ======================================
    # SOBEL + BLUR
    # ======================================
    blurred = cv2.GaussianBlur(
        noisy_image,
        (blur_kernel, blur_kernel),
        0
    )

    start = time.time()

    sobelx = cv2.Sobel(
        blurred,
        cv2.CV_64F,
        1,
        0,
        ksize=3
    )

    sobely = cv2.Sobel(
        blurred,
        cv2.CV_64F,
        0,
        1,
        ksize=3
    )

    sobel = cv2.magnitude(sobelx, sobely)
    sobel = cv2.convertScaleAbs(sobel)

    sobel_time = time.time() - start

    # ======================================
    # PREWITT
    # ======================================
    start = time.time()

    prewitt = prewitt_edge(noisy_image)

    prewitt_time = time.time() - start

    # ======================================
    # CANNY
    # ======================================
    start = time.time()

    canny = cv2.Canny(noisy_image, 100, 200)

    canny_time = time.time() - start

    # ======================================
    # METRICS
    # ======================================
    st.markdown("## ⏱️ Waktu Proses")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Sobel",
        f"{sobel_time:.5f} sec"
    )

    col2.metric(
        "Prewitt",
        f"{prewitt_time:.5f} sec"
    )

    col3.metric(
        "Canny",
        f"{canny_time:.5f} sec"
    )

    # ======================================
    # GRID IMAGE
    # ======================================
    st.markdown("## 📊 Hasil Perbandingan")

    c1, c2 = st.columns(2)

    with c1:
        st.image(
            noisy_image,
            caption="Original + Noise",
            use_container_width=True
        )

    with c2:
        st.image(
            sobel,
            caption="Sobel + Gaussian Blur",
            use_container_width=True
        )

    c3, c4 = st.columns(2)

    with c3:
        st.image(
            prewitt,
            caption="Prewitt",
            use_container_width=True
        )

    with c4:
        st.image(
            canny,
            caption="Canny",
            use_container_width=True
        )

    # ======================================
    # ANALYSIS
    # ======================================
    st.markdown("## 📝 Analisis")

    st.info("""
    • Sobel cukup sensitif terhadap noise namun membaik setelah Gaussian Blur.  
    • Prewitt menghasilkan deteksi tepi yang mirip Sobel namun sedikit lebih kasar.  
    • Canny menghasilkan edge paling bersih dan stabil pada citra noisy.  
    """)

else:
    st.warning("📤 Silakan upload gambar terlebih dahulu.")