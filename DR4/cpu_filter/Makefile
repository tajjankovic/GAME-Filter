CXX ?= g++
COMMON = -std=c++17 -O3 -march=native -fPIC -Wall -Wextra -fno-fast-math
libgame_cpu.so: profile.o refine.o screen.o trials.o
	$(CXX) -shared -o $@ $^
profile.o: profile.cpp
	$(CXX) $(COMMON) -ffp-contract=fast -c -o $@ $<
refine.o: refine.cpp
	$(CXX) $(COMMON) -ffp-contract=off -c -o $@ $<
screen.o: screen.cpp
	$(CXX) $(COMMON) -mavx2 -mfma -ffp-contract=off -c -o $@ $<
trials.o: trials.cpp
	$(CXX) $(COMMON) -ffp-contract=off -c -o $@ $<
PROFILE_ARCH ?= $(if $(filter x86_64,$(shell uname -m)),-march=native,)
portable: libgame_profile.so
libgame_profile.so: profile.cpp
	$(CXX) -std=c++17 -O3 $(PROFILE_ARCH) -fPIC -fno-fast-math -ffp-contract=fast -shared -o $@ $<
clean:
	rm -f profile.o refine.o screen.o trials.o libgame_cpu.so libgame_profile.so
.PHONY: clean portable
