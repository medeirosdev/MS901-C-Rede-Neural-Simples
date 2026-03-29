CXX = g++
CXXFLAGS = -std=c++17 -Wall -O2

all: neural

neural: src/main.cpp
	$(CXX) $(CXXFLAGS) -o neural src/main.cpp

clean:
	rm -f neural
