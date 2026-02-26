cmake_minimum_required(VERSION 3.10)
project(YOLOv8_CPP_Inference)

# 1. C++ Standard festlegen
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 2. OpenCV Paket suchen
# 'REQUIRED' bricht den Vorgang ab, falls OpenCV nicht gefunden wird
find_package(OpenCV REQUIRED)

# 3. Den Pfad zu den Header-Dateien inkludieren
include_directories(${OpenCV_INCLUDE_DIRS})

# 4. Das Executable (die ausführbare Datei) definieren
add_executable(yolo_app main.cpp)

# 5. Die OpenCV-Bibliotheken mit dem Programm verknüpfen
target_link_libraries(yolo_app ${OpenCV_LIBS})

# Optional: Konsolen-Output zur Bestätigung
message(STATUS "OpenCV library status:")
message(STATUS "    version: ${OpenCV_VERSION}")
message(STATUS "    libraries: ${OpenCV_LIBS}")
message(STATUS "    include path: ${OpenCV_INCLUDE_DIRS}")