yolo export model=Models/yolov8n-seg.pt format=onnx opset=12 simplify=False
python -m onnxslim Models/yolov8n-seg.onnx Models/yolov8n-seg-slim.onnx


cd ~
git clone https://github.com/opencv/opencv.git
git clone https://github.com/opencv/opencv_contrib.git

# Navigate and switch to version 4.7.0
cd opencv
git checkout 4.7.0
cd ../opencv_contrib
git checkout 4.7.0

cd ~/opencv
mkdir build && cd build

cmake -D CMAKE_BUILD_TYPE=RELEASE \
      -D CMAKE_INSTALL_PREFIX=/usr/local \
      -D OPENCV_EXTRA_MODULES_PATH=../../opencv_contrib/modules \
      -D OPENCV_GENERATE_PKGCONFIG=ON \
      -D WITH_GTK=ON \
      -D WITH_V4L=ON \
      -D BUILD_EXAMPLES=OFF ..

# Compile (use all available CPU cores)
make -j$(nproc)

# Install
sudo make install
sudo ldconfig