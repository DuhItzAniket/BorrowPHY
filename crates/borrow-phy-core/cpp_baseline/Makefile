CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -fstack-protector-strong -D_FORTIFY_SOURCE=2 -Wformat -Wformat-security
CUDA_HOME ?= /usr/local/cuda
TENSORRT_INC_DIR ?= /usr/include/x86_64-linux-gnu
TENSORRT_LIB_DIR ?= /usr/lib/x86_64-linux-gnu

.PHONY: all mock cuda bugs clean

all: mock bugs

mock: baseline_rx_mock

baseline_rx_mock: baseline_rx.cpp
	$(CXX) $(CXXFLAGS) -DBORROWPHY_MOCK_GPU baseline_rx.cpp -o baseline_rx_mock

cuda: baseline_rx_cuda

baseline_rx_cuda: baseline_rx.cpp
	$(CXX) $(CXXFLAGS) -DBORROWPHY_CUDA_TRT baseline_rx.cpp \
		-I$(CUDA_HOME)/include -I$(TENSORRT_INC_DIR) -I/usr/include/x86_64-linux-gnu \
		-L$(CUDA_HOME)/lib64 -L$(TENSORRT_LIB_DIR) -L/usr/lib/x86_64-linux-gnu \
		-Wl,-rpath,$(TENSORRT_LIB_DIR) -Wl,-rpath,$(CUDA_HOME)/lib64 \
		-lnvinfer -lcudart -o baseline_rx_cuda

bugs: bug_injection
	./bug_injection

bug_injection: bug_injection.cpp
	$(CXX) $(CXXFLAGS) -Werror bug_injection.cpp -pthread -o bug_injection

clean:
	rm -f baseline_rx_mock baseline_rx_cuda bug_injection
