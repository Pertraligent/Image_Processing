import cv2
import numpy as np

def phan_nguong(imgin):
        M, N = imgin.shape
        imgout = np.zeros((M,N), np.uint8)
        for x in range(0, M):
            for y in range(0, N):
                r = imgin[x,y]
                if r == 63:
                    s = 255
                else:
                    s = 0
                imgout[x,y]=np.uint8(s)
        imgout = cv2.medianBlur(imgout, 7)
        return imgout

def mixed_shape_predict(imgin):
    imgout = cv2.cvtColor(imgin, cv2.COLOR_GRAY2RGB)
    temp = phan_nguong(imgin)
    _, threshold= cv2.threshold(temp, 127, 255,cv2.THRESH_BINARY) 
    contours,_ = cv2.findContours(threshold, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE) 
    for cnt in contours: 
        approx = cv2.approxPolyDP(cnt, 0.01*cv2.arcLength(cnt,True), True) 
        m = cv2.moments(cnt)
        hu=cv2.HuMoments(m)
        x, y = approx.ravel()[0], approx.ravel()[1]

        if  0.159170 <=hu[0,0]<= 0.16620: 
            x, y = approx.ravel()[0], approx.ravel()[1]
            cv2.putText(imgout, 'Hinh Tron', (x,y),cv2.FONT_HERSHEY_DUPLEX,1,(255,255,255))
                
        if   0.16623<= hu[0,0] <=0.186203:
            x, y = approx.ravel()[0], approx.ravel()[1]
            cv2.putText(imgout, 'Hinh Vuong', (x,y),cv2.FONT_HERSHEY_DUPLEX,1,(255,255,255))
                
        if  hu[0,0] >= 0.186204:
            x, y = approx.ravel()[0], approx.ravel()[1]
            cv2.putText(imgout, 'Hinh Tam Giac', (x,y),cv2.FONT_HERSHEY_DUPLEX,1,(255,255,255))
    return imgout

def shape_predict(imgin):
    temp = phan_nguong(imgin)
    m = cv2.moments(temp)
    Hu = cv2.HuMoments(m)
    if 0.000620 <= Hu[0,0] <= 0.000630 :
        s = 'HinhTron'
    elif 0.000644 <= Hu[0,0] <= 0.000668:
        s = 'HinhVuong'
    elif 0.000725 <= Hu[0,0] <= 0.000751:
        s = 'HinhTamGiac'
    else:
        s='Unknown'
    imgout = imgin.copy()
    cv2.putText(imgout, s, (10,30), cv2.FONT_HERSHEY_DUPLEX, 1, (255,255,255))
    return imgout