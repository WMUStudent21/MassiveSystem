# Linux / WSL.
#   make            -> nbody (benchmark), validate
#   make visual     -> SDL2 viewer (needs libsdl2-dev)
# Parameters:  make clean && make DEFS="-DTHETA=0.7 -DDT=0.1"
OPT  ?= -O3 -march=native
DEFS ?=

WARN       = -Wall -Wextra -Wpedantic -Wshadow
ALL_CFLAGS = -std=c11 $(OPT) $(WARN) -fopenmp $(DEFS) $(CFLAGS)
LDLIBS    += -lm

all: nbody validate

nbody: main.c nbody.c nbody.h
	$(CC) $(ALL_CFLAGS) -o $@ main.c nbody.c $(LDLIBS)

validate: validate.c nbody.c nbody.h
	$(CC) $(ALL_CFLAGS) -o $@ validate.c nbody.c $(LDLIBS)

visual: visual.c nbody.c nbody.h
	$(CC) $(ALL_CFLAGS) -o $@ visual.c nbody.c $(shell sdl2-config --cflags --libs) $(LDLIBS)

clean:
	rm -f nbody validate visual

.PHONY: all clean
