/*
 * visual.c - SDL2 viewer: ./visual <threads> <particles> [seed]
 *
 * Keys: Esc/close = quit, Space = pause, Up/Down = more/fewer steps per frame.
 */
#include "nbody.h"

#include <SDL.h>
#include <stdio.h>
#include <stdlib.h>

#define WIN 800

int main(int argc, char *argv[])
{
    if (argc < 3 || argc > 4) {
        fprintf(stderr, "usage: %s <threads> <particles> [seed]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const int threads = parse_int_arg(argv[1], "threads", 1);
    const int n = parse_int_arg(argv[2], "particles", 2);
    const uint64_t seed = (argc == 4) ? (uint64_t)parse_int_arg(argv[3], "seed", 0) : 42u;

    Particle *p = (Particle *)malloc((size_t)n * sizeof *p);
    Vec2 *acc = (Vec2 *)malloc((size_t)n * sizeof *acc);
    int *order = (int *)malloc((size_t)n * sizeof *order);
    SDL_Point *pts = (SDL_Point *)malloc((size_t)n * sizeof *pts);
    if (!p || !acc || !order || !pts) {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }

    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
        fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        return EXIT_FAILURE;
    }
    SDL_Window *window = SDL_CreateWindow("N-body", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
                                          WIN, WIN, SDL_WINDOW_SHOWN);
    if (!window) {
        fprintf(stderr, "SDL_CreateWindow failed: %s\n", SDL_GetError());
        SDL_Quit();
        return EXIT_FAILURE;
    }
    SDL_Renderer *renderer = SDL_CreateRenderer(window, -1,
                                                SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);
    if (!renderer) {
        fprintf(stderr, "SDL_CreateRenderer failed: %s\n", SDL_GetError());
        SDL_DestroyWindow(window);
        SDL_Quit();
        return EXIT_FAILURE;
    }

    init_disk(p, n, seed);
    Tree tree;
    tree_init(&tree);
    tree_build(&tree, p, n);
    tree_body_order(&tree, n, order);
    accel_bh(&tree, p, n, order, THETA, SOFTENING, acc, threads);

    const double scale = WIN / BOX;
    int running = 1, paused = 0, steps_per_frame = 2;
    long long step = 0, frames = 0, steps_at_last = 0;
    Uint32 last_title = SDL_GetTicks();

    while (running) {
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {   /* the original had no event loop: window froze */
            if (ev.type == SDL_QUIT) running = 0;
            if (ev.type == SDL_KEYDOWN) {
                switch (ev.key.keysym.sym) {
                case SDLK_ESCAPE: running = 0; break;
                case SDLK_SPACE: paused = !paused; break;
                case SDLK_UP: steps_per_frame *= 2; break;
                case SDLK_DOWN: if (steps_per_frame > 1) steps_per_frame /= 2; break;
                default: break;
                }
            }
        }

        if (!paused) {
            for (int s = 0; s < steps_per_frame; s++, step++) {
                kick(p, acc, n, 0.5 * DT, threads);
                drift(p, n, DT, threads);
                tree_build(&tree, p, n);
                tree_body_order(&tree, n, order);
                accel_bh(&tree, p, n, order, THETA, SOFTENING, acc, threads);
                kick(p, acc, n, 0.5 * DT, threads);
            }
        }

        int visible = 0;
        for (int i = 0; i < n; i++) {
            double sx = p[i].x * scale, sy = WIN - p[i].y * scale;   /* y up */
            if (sx >= 0 && sx < WIN && sy >= 0 && sy < WIN) {
                pts[visible].x = (int)sx;
                pts[visible].y = (int)sy;
                visible++;
            }
        }
        SDL_SetRenderDrawColor(renderer, 0, 0, 0, 255);
        SDL_RenderClear(renderer);
        SDL_SetRenderDrawColor(renderer, 255, 255, 255, 255);
        SDL_RenderDrawPoints(renderer, pts, visible);
        SDL_RenderPresent(renderer);
        frames++;

        Uint32 now = SDL_GetTicks();
        if (now - last_title >= 1000) {
            char title[160];
            double secs = (now - last_title) / 1000.0;
            snprintf(title, sizeof title, "N-body  N=%d  t=%.0f  %.0f steps/s  %lld fps  %d steps/frame%s",
                     n, step * (double)DT, (step - steps_at_last) / secs, frames, steps_per_frame,
                     paused ? "  [paused]" : "");
            SDL_SetWindowTitle(window, title);
            last_title = now;
            steps_at_last = step;
            frames = 0;
        }
    }

    tree_free(&tree);
    free(pts);
    free(order);
    free(acc);
    free(p);
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();
    return 0;
}
