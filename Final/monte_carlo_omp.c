/*
 * Monte Carlo Integration with OpenMP — N-Dimensional
 * =====================================================
 * Computes: ∫₀¹...∫₀¹ e^{-(x₁² + x₂² + ... + x_d²)} dx₁...dx_d
 * Supports arbitrary dimensions via command-line argument.
 *
 * Compile (GCC):  gcc -O2 -fopenmp -o monte_carlo_omp.exe monte_carlo_omp.c -lm
 * Usage: monte_carlo_omp.exe <total_samples> <batch_size> <seed> <num_threads> <dimensions> <output_file>
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define MAX_DIM 20

/* Thread-safe LCG RNG */
typedef struct {
    unsigned long long state;
} RNG;

void rng_init(RNG *rng, unsigned long long seed) {
    rng->state = seed;
}

double rng_uniform(RNG *rng) {
    rng->state = rng->state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)(rng->state >> 11) / (double)(1ULL << 53);
}

/* N-dimensional integrand: f(x1,...,xd) = e^{-(x1² + x2² + ... + xd²)} */
double integrand_nd(double *x, int dim) {
    double sum = 0.0;
    for (int i = 0; i < dim; i++) {
        sum += x[i] * x[i];
    }
    return exp(-sum);
}

int main(int argc, char *argv[]) {
    if (argc < 7) {
        printf("Usage: %s <total_samples> <batch_size> <seed> <num_threads> <dimensions> <output_file>\n", argv[0]);
        return 1;
    }

    long long total_samples = atoll(argv[1]);
    long long batch_size    = atoll(argv[2]);
    unsigned long long seed = (unsigned long long)atoll(argv[3]);
    int num_threads         = atoi(argv[4]);
    int dimensions          = atoi(argv[5]);
    char *output_file       = argv[6];

    if (dimensions < 1 || dimensions > MAX_DIM) {
        fprintf(stderr, "Error: dimensions must be 1-%d, got %d\n", MAX_DIM, dimensions);
        return 1;
    }

    int n_batches = (int)(total_samples / batch_size);
    omp_set_num_threads(num_threads);

    FILE *fp = fopen(output_file, "w");
    if (!fp) {
        fprintf(stderr, "Error: Cannot open output file %s\n", output_file);
        return 1;
    }
    fprintf(fp, "checkpoint,n_samples,estimate,variance,batch_time_ms\n");

    double running_sum = 0.0;
    double running_sum_sq = 0.0;
    long long n_processed = 0;

    printf("Monte Carlo Integration with OpenMP (N-Dimensional)\n");
    printf("====================================================\n");
    printf("Dimensions:     %d\n", dimensions);
    printf("Total samples:  %lld\n", total_samples);
    printf("Batch size:     %lld\n", batch_size);
    printf("Num batches:    %d\n", n_batches);
    printf("Seed:           %llu\n", seed);
    printf("OpenMP threads: %d\n", num_threads);
    printf("\n");

    double total_start = omp_get_wtime();

    for (int batch = 0; batch < n_batches; batch++) {
        double batch_start = omp_get_wtime();
        double batch_sum = 0.0;
        double batch_sum_sq = 0.0;

        #pragma omp parallel reduction(+:batch_sum, batch_sum_sq)
        {
            int tid = omp_get_thread_num();
            RNG local_rng;
            rng_init(&local_rng, seed + (unsigned long long)batch * 1000000ULL +
                     (unsigned long long)tid * 7919ULL);

            long long samples_per_thread = batch_size / num_threads;
            long long extra = (tid < (batch_size % num_threads)) ? 1 : 0;
            long long my_samples = samples_per_thread + extra;

            double x[MAX_DIM];

            for (long long i = 0; i < my_samples; i++) {
                for (int d = 0; d < dimensions; d++) {
                    x[d] = rng_uniform(&local_rng);
                }
                double f = integrand_nd(x, dimensions);
                batch_sum += f;
                batch_sum_sq += f * f;
            }
        }

        double batch_end = omp_get_wtime();
        double batch_time_ms = (batch_end - batch_start) * 1000.0;

        running_sum += batch_sum;
        running_sum_sq += batch_sum_sq;
        n_processed += batch_size;

        /* Volume of [0,1]^d = 1.0, so estimate = (1/N) * sum */
        double estimate = running_sum / (double)n_processed;
        double mean_f_sq = running_sum_sq / (double)n_processed;
        double var_f = mean_f_sq - estimate * estimate;
        double var_estimate = var_f / (double)n_processed;

        fprintf(fp, "%d,%lld,%.15f,%.15e,%.3f\n",
                batch + 1, n_processed, estimate, var_estimate, batch_time_ms);

        printf("  Checkpoint %2d: %lld samples, estimate = %.10f, "
               "variance = %.4e, time = %.1f ms\n",
               batch + 1, n_processed, estimate, var_estimate, batch_time_ms);
    }

    double total_end = omp_get_wtime();
    double total_time_ms = (total_end - total_start) * 1000.0;

    printf("\nDimensions:     %d\n", dimensions);
    printf("Final estimate: %.10f\n", running_sum / (double)n_processed);
    printf("Total time:     %.1f ms\n", total_time_ms);
    printf("Throughput:     %.1f M samples/sec\n",
           (double)total_samples / total_time_ms / 1000.0);

    fclose(fp);
    printf("Checkpoints saved to: %s\n", output_file);

    return 0;
}