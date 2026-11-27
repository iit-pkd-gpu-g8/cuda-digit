# disable built in suffix rules as there are seperate rules for cpp and cuda object files
.SUFFIXES:

NVCC := nvcc
CXX := g++
NVCCFLAGS := -O3 -Iinclude
CXXFLAGS := -O3 -Wall -Iinclude
LDFLAGS := -lcudart

TARGET := cuda-digit
CU_SRCS := $(wildcard src/*.cu)
CPP_SRCS := $(wildcard src/*.cpp)

OBJS := $(CU_SRCS:.cu=.cu.o) $(CPP_SRCS:.cpp=.cpp.o)

# rules
all: $(TARGET)

$(TARGET): $(OBJS)
	$(NVCC) $^ -o $@ $(LDFLAGS)

src/%.cu.o: src/%.cu
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

src/%.cpp.o: src/%.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJS) $(TARGET)
