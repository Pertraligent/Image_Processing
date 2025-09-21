import numpy as np
import cv2


def FrequencyFiltering(imgin, H):
    L = 256
    M,N = imgin.shape
    f = imgin.astype(np.float64)

    # Bước 1: DFT
    F = np.fft.fft2(f)

    # Bước 2: Shift vào giữa
    F = np.fft.fftshift(F)

    # Bước 3: Nhân F với H
    G = F * H

    # Bước 4: Shift ngược lại
    G = np.fft.ifftshift(G)  # << Đúng là ifftshift, không phải fftshift

    # Bước 5: IDFT
    g = np.fft.ifft2(G)

    # Lấy phần thực, chuẩn hóa về uint8
    gR = np.real(g)
    gR = np.clip(gR, 0, L - 1)
    imgout = gR.astype(np.uint8)
    return imgout

def CreateMotionFilter(M,N):
    H= np.zeros((M,N), np.complex64)
    a= 0.1
    b=0.1
    T = 1.0
    phi_prev =0.0
    for u in range(0,M):
        for v in range(0,N):
            phi = np.pi*((u-M//2)*a + (v-N//2)*b)
            if abs(phi) < 1.0e-6:
                phi = phi_prev
            RE = T*np.sin(phi)/phi*np.cos(phi)
            IM = -T*np.sin(phi)/phi*np.sin(phi)
            H.real[u,v] = RE
            H.imag[u,v] = IM
            phi_prev = phi
    return H

def CreateMotion(imgin) :
    if len(imgin.shape) == 3:
        if imgin.shape[2] == 3:
            imgin = cv2.cvtColor(imgin, cv2.COLOR_BGR2GRAY)
        elif imgin.shape[2] == 1:
            imgin = imgin[:, :, 0]
    M,N = imgin.shape
    H = CreateMotionFilter(M,N)
    imgout = FrequencyFiltering(imgin, H)
    return imgout     

def CreateMotionInverseFilter(M,N):
    H = np.zeros((M,N), np.complex64)
    T =1
    a= 0.1
    b=0.1
    phi_prev =0.0
    for u in range(0,M):
        for v in range(0,N):
            phi = np.pi*((u-M//2)*a + (v-N//2)*b)
            mau_so= np.sin(phi)
            if abs(mau_so)< 1.0e-6:
                phi= phi_prev
            RE = phi/(T*np.sin(phi))* np.cos(phi)
            IM = phi/T
            H.real[u,v] = RE
            H.imag[u,v] = IM
            phi_prev = phi
    return H

# def CreateInverseMotionFilter(M, N):
#     H = CreateMotionFilter(M, N)
#     H_inv = np.zeros_like(H)

#     epsilon = 1.0e-6  # Tránh chia 0

#     for u in range(M):
#         for v in range(N):
#             mag = np.abs(H[u, v])
#             if mag < epsilon:
#                 H_inv[u, v] = 0  # hoặc để giá trị nhỏ
#             else:
#                 H_inv[u, v] = 1 / H[u, v]
#     return H_inv

def DeMotion(imgin) :
    if len(imgin.shape) == 3:
        if imgin.shape[2] == 3:
            imgin = cv2.cvtColor(imgin, cv2.COLOR_BGR2GRAY)
        elif imgin.shape[2] == 1:
            imgin = imgin[:, :, 0]
    M,N = imgin.shape
    H = CreateMotionInverseFilter(M,N)
    imgout = FrequencyFiltering(imgin, H)
    return imgout  
