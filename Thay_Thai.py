import numpy as np
import cv2

def Extract3Channel(imgin):
    # ảnh màu của opencv là BGR
    M,N ,C = imgin.shape
    imgout = np.zeros((2*M,2*N,C), np.uint8)
    # ảnh gốc thứ nhất trên-bên trái
    imgout[0:M,0:N,:]= imgin
    temp = np.zeros((M,N,C), np.uint8)
    for x in range(0,M):
        for y in range(0,N):
            # ảnh R thứ 2 trên-bên phải
            R = imgin[x,y,2]
            temp[x,y,2] = R
    imgout[0:M, N:2*N,:]= temp

    temp = np.zeros((M,N,C), np.uint8)
    for x in range(0,M):
        for y in range(0,N):
            # ảnh G thứ nhất dưới-bên trái
            G = imgin[x,y,1]
            temp[x,y,1] = G
    imgout[M:2*M, 0:N,:]= temp

    temp = np.zeros((M,N,C), np.uint8)
    for x in range(0,M):
        for y in range(0,N):
            # ảnh G thứ 2 dưới-bên phải
            B = imgin[x,y,0]
            temp[x,y,0] = B
    imgout[M:2*M, N:2*N,:]= temp
    return imgout

def GetColor(imgin, x, y):
    imgout = imgin.copy()
    R = imgin[x, y, 2]
    G = imgin[x, y, 1]
    B = imgin[x, y, 0]

    s = 'pixel(%d,%d) có R = %3d, G = %3d, B = %3d' % (x, y, R, G, B)
    cv2.putText(imgout, s, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (244, 164, 96), 1)
    return imgout

def ColorGray(imgin):
    M,N,_ = imgin.shape
    imgout = np.zeros((M,N), np.uint8)
    for x in range(0,M):
        for y in range(0,N):
            R = imgin[x, y, 2]
            G = imgin[x, y, 1]
            B = imgin[x, y, 0]
            Gray = 0.299*R+ 0.587*G+ 0.114*B
            # tổng thừa số nhân thêm =1
            imgout[x,y] = np.uint8(Gray)
    return imgout

def PhanNguong(imgin):
    L = 256
    nguong =100
    if len(imgin.shape) == 3 and imgin.shape[2] == 3:
        M,N,_ = imgin.shape
        imgout = np.zeros((M,N), np.uint8)
        for x in range(0,M):
            for y in range(0,N):
                R = imgin[x, y, 2]
                G = imgin[x, y, 1]
                B = imgin[x, y, 0]
                Gray = 0.299*R+ 0.587*G+ 0.114*B
                if Gray > nguong:
                    imgout[x,y] = (L-1)
                else:
                    imgout[x,y] =0
    else:
        # Ảnh xám hoặc ảnh 1 kênh
        M, N = imgin.shape[:2]
        imgout = np.zeros((M, N), np.uint8)
        for x in range(M):
            for y in range(N):
                Gray = imgin[x, y]
                imgout[x, y] = (L - 1) if Gray > nguong else 0
    return imgout

def Histogram(imgin, color):
    L = 256
    M, N = imgin.shape
    imgout = np.zeros((M,L,3), np.uint8) + np.uint8(255)
    h = np.zeros(L, np.int32)
    for x in range(0, M):
        for y in range(0,N):
            r = imgin[x,y]
            h[r] = h[r]+1
    p = 1.0*(h/(M*N))
    scale = 6000
    for r in range(0, L):
        cv2.line(imgout, (r,0), (r , M-1-np.int32(scale*p[r])), color )
    return imgout

def HistogramColor(imgin):
    # Lấy kích thước ảnh đầu vào
    M, N, C = imgin.shape
    
    # Tách kênh màu
    R = imgin[:, :, 2]
    G = imgin[:, :, 1]
    B = imgin[:, :, 0]
    
    # Tạo ảnh histogram từng kênh (giả sử Histogram trả về ảnh kích thước (h, w, 3))
    histR = Histogram(R, (0, 0, 255))
    histG = Histogram(G, (0, 255, 0))
    histB = Histogram(B, (255, 0, 0))
    
    h, w, c = histR.shape  # Lấy kích thước ảnh histogram
    
    # Tạo imgout với chiều ngang gấp 3 lần để chứa 3 ảnh nằm ngang
    imgout = np.zeros((h, w*3, c), np.uint8)
    
    imgout[:, 0:w, :] = histR
    imgout[:, w:2*w, :] = histG
    imgout[:, 2*w:3*w, :] = histB
    
    return imgout

def HistogramColorCurve(imgin):
    L = 256
    R = imgin[:,:,2]
    G=imgin[:,:,1]
    B=imgin[:,:,0]

    M, N = R.shape
    imgout = np.zeros((M,L,3), np.uint8) + np.uint8(255)
    h = np.zeros(L, np.int32)
    for x in range(0, M):
        for y in range(0,N):
            r = R[x,y]
            h[r] = h[r]+1
    p = 1.0*(h/(M*N))
    scale = 15000
    for r in range(0, L-1):
        x1 = r
        y1 = M-1-np.int32(scale*p[r])
        x2 = r+1
        y2 = M-1-np.int32(scale*p[r+1])
        cv2.line(imgout,(x1,y1),(x2,y2), (0,0,255) )
    return imgout