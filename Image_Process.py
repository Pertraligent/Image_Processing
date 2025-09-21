import tkinter as tk
from tkinter.filedialog import Open
from tkinter.filedialog import asksaveasfilename

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator

import Chapter3 as c3
import Chapter4 as c4
import Chapter5 as c5
import Chapter9 as c9
import Thay_Thai as TT

class App(tk.Tk):
    #menu
    def	__init__(self):
        super().__init__()
        self.title('Thị Giác Máy')
        self.geometry('850x100')
        self.resizable(False, False)
        self.imgin = None
        self.imgout = None
        self.filename = None

        self.model = YOLO('yolov8n.pt', task='detect') #dung yolov8n

        menu = tk.Menu(self)
        file_menu = tk.Menu(menu, tearoff=0)
        file_menu.add_command(label="Open Gray Image", command = self.mnu_open_image_click)
        file_menu.add_command(label="Open Color Image", command = self.mnu_open_color_image_click)
        file_menu.add_command(label="Save Image", command = self.mnu_save_image_click)

        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.destroy)
        menu.add_cascade(label="File", menu=file_menu)

        self.yolo_menu = tk.Menu(menu, tearoff=0)
        self.yolo_menu.add_command(label="Predict", command = self.mnu_yolo_predict_click)
        menu.add_cascade(label="Yolo", menu=self.yolo_menu)

        self.shape_menu = tk.Menu(menu, tearoff=0)
        self.shape_menu.add_command(label="Predict", command = self.mnu_shape_predict_click)
        self.shape_menu.add_command(label="MultiPredict", command = self.mnu_mixed_shape_predict_click)
        menu.add_cascade(label="Shape", menu=self.shape_menu)

        self.Intensive_tranfer_menu = tk.Menu(menu, tearoff=0)
        self.Intensive_tranfer_menu.add_command(label="Negative", command = self.mnu_c3_negative_click)
        self.Intensive_tranfer_menu.add_command(label="NegativeColor", command = self.mnu_c3_negativeColor_click)
        self.Intensive_tranfer_menu.add_command(label="Logarit", command = self.mnu_c3_logarit_click)
        self.Intensive_tranfer_menu.add_command(label="Gamma", command = self.mnu_c3_power_click)
        self.Intensive_tranfer_menu.add_command(label="PiecewiseLine", command = self.mnu_c3_PicewiseLine_click)
        self.Intensive_tranfer_menu.add_command(label="Threshold", command = self.mnu_TT_Phan_Nguong_click)
        self.Intensive_tranfer_menu.add_command(label="Color Gray", command = self.mnu_TT_Color_Gray_click)
        self.Intensive_tranfer_menu.add_command(label="Extract Color", command = self.mnu_TT_Thay_Thai_click)
        self.Intensive_tranfer_menu.add_command(label="Get Color", command = self.mnu_TT_Get_Color_click)
        menu.add_cascade(label="Intensive transformation", menu=self.Intensive_tranfer_menu) 

        self.Histogram_menu = tk.Menu(menu, tearoff=0)
        self.Histogram_menu.add_command(label="Histogram", command = self.mnu_c3_Histogram_click)
        self.Histogram_menu.add_command(label="Hist Equal", command = self.mnu_c3_HistEqual_click)
        self.Histogram_menu.add_command(label="Local Histogram", command = self.mnu_c3_LocaloHistogram_click)
        self.Histogram_menu.add_command(label="Histogram Static", command = self.mnu_c3_HistogramStat_click)
        self.Histogram_menu.add_command(label="Histogram Color", command = self.mnu_TT_Histogram_Color_click)
        self.Histogram_menu.add_command(label="Histogram Curve", command = self.mnu_TT_Histogram_Color_Curve_click)
        menu.add_cascade(label="Histogram", menu=self.Histogram_menu)

        self.Frequency_filter_menu = tk.Menu(menu, tearoff=0)
        self.Frequency_filter_menu.add_command(label="Spectrum", command = self.mnu_c4_spectrum_click)
        self.Frequency_filter_menu.add_command(label="Draw Period Noise Filter", command = self. mnu_c4_draw_period_filter_click)
        self.Frequency_filter_menu.add_command(label="Draw Not Filter", command = self.mnu_c4_draw_not_filter_click)
        self.Frequency_filter_menu.add_command(label="Remove Moire Simple", command = self. mnu_c4_remove_moire_simple_click)
        self.Frequency_filter_menu.add_command(label="Remove Period Noise", command = self. mnu_c4_remove_period_noise_click)
        menu.add_cascade(label="Frequency Filtering", menu=self.Frequency_filter_menu)

        self.Spatial_fillering_menu = tk.Menu(menu, tearoff=0)
        self.Spatial_fillering_menu.add_command(label="Smooth Box", command = self.mnu_c3_smooth_box_click)
        self.Spatial_fillering_menu.add_command(label="Smooth Gaussian", command = self.mnu_c3_smooth_Gaussian_click)
        self.Spatial_fillering_menu.add_command(label="median filter", command = self.mnu_c3_median_filter_click)
        self.Spatial_fillering_menu.add_command(label="Sharp", command = self.mnu_c3_Sharp_click)
        self.Spatial_fillering_menu.add_command(label="Gradient", command = self.mnu_c3_Gradient_click)
        menu.add_cascade(label="Spatial Fillering", menu=self.Spatial_fillering_menu)

        self.Morphological_operation_menu = tk.Menu(menu, tearoff=0)
        self.Morphological_operation_menu.add_command(label="Erosion", command = self.mnu_c9_erosion_click)
        self.Morphological_operation_menu.add_command(label="Dilation", command = self.mnu_c9_Dilation_click)
        self.Morphological_operation_menu.add_command(label="Duality", command = self.mnu_c9_Duality_click)
        self.Morphological_operation_menu.add_command(label="Contour", command = self.mnu_c9_Coutour_click)
        self.Morphological_operation_menu.add_command(label="ConvexHull", command = self.mnu_c9_ConvexHull_click)
        self.Morphological_operation_menu.add_command(label="Defect_Detect", command = self.mnu_c9_defect_detect_click)
        self.Morphological_operation_menu.add_command(label="Hole_Fill", command = self.mnu_c9_holle_fill_click)
        self.Morphological_operation_menu.add_command(label="Connected_Components", command = self.mnu_c9_connected_components_click)
        self.Morphological_operation_menu.add_command(label="Remove_Small_Rice", command = self.mnu_c9_Remove_Small_Rice_click)
        self.Morphological_operation_menu.add_command(label="Count_Rice", command = self.mnu_c9_Count_Rice_click)
        menu.add_cascade(label="Morphological Operations", menu=self.Morphological_operation_menu)

        self.Motion_noise_handling_menu = tk.Menu(menu, tearoff=0)       
        self.Motion_noise_handling_menu.add_command(label="Create Motion", command = self.mnu_c5_create_motion_click)
        self.Motion_noise_handling_menu.add_command(label="DeMotion", command = self.mnu_c5_demotion_click)
        self.Motion_noise_handling_menu.add_command(label="DeMotionNoise", command = self.mnu_c5_demotion_noise_click)
        menu.add_cascade(label="Motion Noise Handling", menu=self.Motion_noise_handling_menu)
        self.config(menu=menu)

    def update_menu_by_image_type(self, is_gray):
        def get_index_by_label(menu, label):
            end_index = menu.index("end")
            if end_index is None:
                return None
            for i in range(end_index + 1):
                if menu.entrycget(i, "label") == label:
                    return i
            return None

        gray_only = {
            self.Intensive_tranfer_menu: ["Negative", "Logarit", "PiecewiseLine", "Threshold"],
            self.Histogram_menu: ["Histogram", "Hist Equal", "Local Histogram", "Histogram Static"],
            self.Morphological_operation_menu: [
                "Erosion", "Dilation", "Duality", "Contour", "ConvexHull",
                "Defect_Detect", "Hole_Fill", "Connected_Components",
                "Remove_Small_Rice", "Count_Rice"
            ]
        }

        color_only = {
            self.Intensive_tranfer_menu: ["NegativeColor", "Color Gray", "Extract Color", "Get Color"],
            self.Histogram_menu: ["Histogram Color", "Histogram Curve"]
        }

        always_enabled = {
            self.Intensive_tranfer_menu: ["Gamma"],
            self.Frequency_filter_menu: [
                "Spectrum", "Draw Period Noise Filter", "Draw Not Filter",
                "Remove Moire Simple", "Remove Period Noise"
            ],
            self.Spatial_fillering_menu: [
                "Smooth Box", "Smooth Gaussian", "median filter", "Sharp", "Gradient"
            ],
            self.Motion_noise_handling_menu: ["Create Motion", "DeMotion", "DeMotionNoise"]
        }

        for menu, items in gray_only.items():
            for label in items:
                idx = get_index_by_label(menu, label)
                if idx is not None:
                    menu.entryconfig(idx, state="normal" if is_gray else "disabled")

        for menu, items in color_only.items():
            for label in items:
                idx = get_index_by_label(menu, label)
                if idx is not None:
                    menu.entryconfig(idx, state="disabled" if is_gray else "normal")

        for menu, items in always_enabled.items():
            for label in items:
                idx = get_index_by_label(menu, label)
                if idx is not None:
                    menu.entryconfig(idx, state="normal")


    def mnu_open_image_click(self):
        ftypes = [('Images', '*.jpg *.tif *.bmp *.png *.jpeg *.webp')]
        dlg = Open(self, filetypes = ftypes, title = 'Open Image')
        self.filename = dlg.show()

        if self.filename != '':
            self.imgin = cv2.imread(self.filename, cv2.IMREAD_GRAYSCALE)
            cv2.imshow('ImageIn', self.imgin)      
            self.is_gray = True
            self.update_menu_by_image_type(self.is_gray)


    def mnu_open_color_image_click(self):
        ftypes = [('Images', '*.jpg *.tif *.bmp *.png *.jpeg *.webp')]
        dlg = Open(self, filetypes = ftypes, title = 'Open Image')
        self.filename = dlg.show()

        if self.filename != '':
            self.imgin = cv2.imread(self.filename, cv2.IMREAD_COLOR)
            cv2.imshow('ImageIn', self.imgin)        
            self.is_gray = False
            self.update_menu_by_image_type(self.is_gray)

    def mnu_save_image_click(self):
        ftypes = [('Images', '*.jpg *.tif *.bmp *.png')]
        filenameout = asksaveasfilename(title = 'Image Save', filetypes = ftypes, 
                                initialfile = self.filename) 
        if filenameout is not None:
            cv2.imwrite(filenameout, self.imgout)

    def mnu_yolo_predict_click(self):
        names = self.model.names
        self.imgout = self.imgin.copy()
        annotator = Annotator(self.imgout)
        results  = self.model.predict(self.imgin, conf = 0.09, verbose=False) #conf giá trị đọc ảnh

        boxes = results[0].boxes.xyxy.cpu()
        clss = results[0].boxes.cls.cpu().tolist()
        confs = results[0].boxes.conf.tolist()
        for box, cls, conf in zip(boxes, clss, confs):
            annotator.box_label(box,label = names[int(cls)] + ' %4.2f' % conf , txt_color=(255,0,0), color=(255,255,255))
        cv2.imshow('ImageOut', self.imgout) 

    def phan_nguong(self, imgin):# Nếu ảnh màu (3 kênh), chuyển về ảnh xám
        # Nếu ảnh có 3 chiều
        if len(imgin.shape) == 3:
            if imgin.shape[2] == 3:
                imgin = cv2.cvtColor(imgin, cv2.COLOR_BGR2GRAY)
            elif imgin.shape[2] == 1:
                imgin = imgin[:, :, 0]
        
        M, N = imgin.shape
        imgout = np.zeros((M,N), np.uint8)
        for x in range(0,M):
            for y in range(0,N):
                r = imgin[x,y]
                if r == 63:
                    s = 255
                else:
                    s = 0
                imgout[x,y]= np.uint8(s)
        imgout = cv2.medianBlur(imgout, 7)    
        return imgout   
           
    def mnu_shape_predict_click(self):
        temp = self.phan_nguong(self.imgin)
        m= cv2.moments(temp)
        Hu= cv2.HuMoments(m)

        if   0.000620 <= Hu[0,0]<=   0.000632: # khoảng max min của các hình cho vào
            s ='Circle'
        elif 0.000640  <= Hu[0,0]<=  0.000668:
            s ='Square'
        elif 0.000725 <= Hu[0,0]<=  0.000751:
            s='Triangular'
        else:
            s='Unknow'
        self.imgout = self.imgin.copy()
        cv2.putText(self.imgout, s, (10,30), cv2.FONT_HERSHEY_DUPLEX, 1, (244, 164, 96))
        cv2.imshow('ImgOut', self.imgout)

    def mnu_mixed_shape_predict_click(self):
        temp = self.phan_nguong(self.imgin)
        _, threshold= cv2.threshold(temp, 127, 255,cv2.THRESH_BINARY) 
        contours,_ = cv2.findContours(threshold, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE) 
        self.imgout = self.imgin.copy()
        for cnt in contours: 
            approx = cv2.approxPolyDP(cnt, 0.01*cv2.arcLength(cnt,True), True) 
            m = cv2.moments(cnt)
            hu=cv2.HuMoments(m)
            x, y = approx.ravel()[0], approx.ravel()[1]

            if  0.159170 <=hu[0,0]<= 0.16620: 
                x, y = approx.ravel()[0], approx.ravel()[1]
                cv2.putText(self.imgout, 'Circle', (x,y),cv2.FONT_HERSHEY_DUPLEX,1,(244, 164, 96))
                    
            if   0.16623<= hu[0,0] <=0.186203:
                x, y = approx.ravel()[0], approx.ravel()[1]
                cv2.putText(self.imgout, 'Square', (x,y),cv2.FONT_HERSHEY_DUPLEX,1,(244, 164, 96))
                    
            if  hu[0,0] >= 0.186204:
                x, y = approx.ravel()[0], approx.ravel()[1]
                cv2.putText(self.imgout, 'Triangular', (x,y),cv2.FONT_HERSHEY_DUPLEX,1,(244, 164, 96))
        cv2.imshow('ImageOut', self.imgout)

    def mnu_c3_negative_click(self):
        self.imgout = c3.Negative(self.imgin)
        cv2.imshow('Imageout', self.imgout) 
    
    def mnu_c3_logarit_click(self):
        self.imgout = c3.Logarit(self.imgin)
        cv2.imshow('Imageout', self.imgout) 

    def mnu_c3_negativeColor_click(self):
        self.imgout = c3.NegativeColor(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_c3_power_click(self):
        self.imgout = c3.Power(self.imgin)
        cv2.imshow('Imageout', self.imgout) 

    def mnu_c3_PicewiseLine_click(self):
        self.imgout = c3.PicewiseLine(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_c3_Histogram_click(self):
        self.imgout = c3.Histogram(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_c3_HistEqual_click(self):     
         #self.imgout = c3.HistEqual(self.imgin)

        self.imgout = cv2.equalizeHist(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_c3_LocaloHistogram_click(self):
        self.imgout = c3.LocalHistogram(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_c3_HistogramStat_click(self):
        self.imgout = c3.HistogramStat(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_c3_smooth_box_click(self):
        self.imgout = cv2.boxFilter(self.imgin, cv2.CV_8UC1,(21,21))
        cv2.imshow('Imageout', self.imgout)

    def mnu_c3_smooth_Gaussian_click(self):
        self.imgout = cv2.GaussianBlur(self.imgin,(43,43),7)
        cv2.imshow('Imageout', self.imgout)

    def mnu_c3_median_filter_click(self):
        self.imgout = cv2.medianBlur(self.imgin,5)
        cv2.imshow('Imageout', self.imgout)

    def mnu_c3_Sharp_click(self):
        self.imgout = c3.Sharp(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_c3_Gradient_click(self):
        self.imgout = c3.Gadient(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_c4_spectrum_click(self):
        self.imgout = c4.Spectrum(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_c4_draw_not_filter_click(self):
        self.imgout = c4.DrawNotchFilter(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_c4_remove_moire_simple_click(self):
        self.imgout = c4.RemoveMoireSmiple(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_c4_draw_period_filter_click(self):
        self.imgout = c4.DrawNotchPeriodFilter(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_c4_remove_period_noise_click(self):
        self.imgout = c4.RemovePeriodNoise(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_c5_create_motion_click(self):
        self.imgout = c5.CreateMotion(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_c5_demotion_click(self):
        self.imgout = c5.DeMotion(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_c5_demotion_noise_click(self):
        temp = cv2.medianBlur(self.imgin, 5)
        self.imgout = c5.DeMotion(temp)
        cv2.imshow('Imageout', self.imgout)

    def mnu_c9_erosion_click(self):
        temp = c9.Erosion(self.imgin)
        self.imgout = c9.Erosion(temp)
        cv2.imshow('Imageout', self.imgout)

    def mnu_c9_Dilation_click(self):
        self.imgout = c9.Dilation(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_c9_Duality_click(self):
        self.imgout = c9.Duality(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_c9_Coutour_click(self):
        self.imgout = c9.Coutour(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_c9_ConvexHull_click(self):
        self.imgout = c9.ConvexHull(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_c9_defect_detect_click(self):
        self.imgout = c9.DefecDetect(self.imgin)
        cv2.imshow('Imageout', self.imgout)      

    def mnu_c9_holle_fill_click(self):
        self.imgout = c9.HoleFill(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_c9_connected_components_click(self):
        self.imgout = c9.ConnectedComponents(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_c9_Remove_Small_Rice_click(self):
        self.imgout = c9.RemoveSmallRice(self.imgin)
        cv2.imshow('Imageout', self.imgout)
    
    def mnu_c9_Count_Rice_click(self):
        self.imgout = c9.CountRice(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_TT_Thay_Thai_click(self):
        self.imgout = TT.Extract3Channel(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_TT_Get_Color_click(self):
        self.imgout = TT.GetColor(self.imgin, 309, 239)
        cv2.imshow('Imageout', self.imgout)

    def mnu_TT_Color_Gray_click(self):
        self.imgout = TT.ColorGray(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_TT_Phan_Nguong_click(self):
        self.imgout = TT.PhanNguong(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_TT_Histogram_Color_click(self):
        self.imgout = TT.HistogramColor(self.imgin)
        cv2.imshow('Imageout', self.imgout)

    def mnu_TT_Histogram_Color_Curve_click(self):
        self.imgout= TT.HistogramColorCurve(self.imgin)
        cv2.imshow('IamegeOut', self.imgout)    

if __name__	==	"__main__":
    app	=	App()
    app.mainloop()
