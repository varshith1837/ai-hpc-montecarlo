/*
 * Monte Carlo Integration with OpenMP
 * ====================================
 * Computes: ∫₀¹∫₀¹ e^{-(x² + y²)} dx dy  using Monte Carlo method
 * with OpenMP parallelization and checkpoint recording.
 *
 * Compile (GCC):    gcc -O2 -fopenmp -o monte_carlo_omp.exe monte_carlo_omp.c -lm
 * Compile (MSVC):   cl /O2 /openmp monte_carlo_omp.c /Fe:monte_carlo_omp.exe
 *
 * Usage: monte_carlo_omp.exe <total_samples> <batch_size> <seed> <num_threads> <output_file>
 * Example: monte_carlo_omp.exe 10000000 1000000 42 4 results/checkpoints.csv
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <omp.h>

/* Simple linear congruential generator for thread-safe RNG */
typedef struct {
    unsigned long long state;
} RNG;

void rng_init(RNG *rng, unsigned long long seed) {
    rng->state = seed;
}

double rng_uniform(RNG *rng) {
    /* LCG parameters (Numerical Recipes) */
    rng->state = rng->state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)(rng->state >> 11) / (double)(1ULL << 53);
}

/* Integrand: f(x, y) = e^{-(x² + y²)} */
double integrand(double x, double y) {
    return exp(-(x * x + y * y));
}

int main(int argc, char *argv[]) {
    if (argc < 6) {
        printf("Usage: %s <total_samples> <batch_size> <seed> <num_threads> <output_file>\n", argv[0]);
        return 1;
    }

    long long total_samples = atoll(argv[1]);
    long long batch_size    = atoll(argv[2]);
    unsigned long long seed = (unsigned long long)atoll(argv[3]);
    int num_threads         = atoi(argv[4]);
    char *output_file       = argv[5];

    int n_batches = (int)(total_samples / batch_size);

    omp_set_num_threads(num_threads);

    /* Open output file */
    FILE *fp = fopen(output_file, "w");
    if (!fp) {
        fprintf(stderr, "Error: Cannot open output file %s\n", output_file);
        return 1;
    }
    fprintf(fp, "checkpoint,n_samples,estimate,variance,batch_time_ms\n");

    double running_sum = 0.0;
    double running_sum_sq = 0.0;
    long long n_processed = 0;

    printf("Monte Carlo Integration with OpenMP\n");
    printf("====================================\n");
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

        /* Parallel Monte Carlo sampling with OpenMP */
        #pragma omp parallel reduction(+:batch_sum, batch_sum_sq)
        {
            int tid = omp_get_thread_num();
            /* Each thread gets a unique seed based on batch, thread ID, and global seed */
            RNG local_rng;
            rng_init(&local_rng, seed + (unsigned long long)batch * 1000000ULL +
                     (unsigned long long)tid * 7919ULL);

            long long samples_per_thread = batch_size / num_threads;
            long long extra = (tid < (batch_size % num_threads)) ? 1 : 0;
            long long my_samples = samples_per_thread + extra;

            for (long long i = 0; i < my_samples; i++) {
                double x = rng_uniform(&local_rng);
                double y = rng_uniform(&local_rng);
                double f = integrand(x, y);
                batch_sum += f;
                batch_sum_sq += f * f;
            }
        }

        double batch_end = omp_get_wtime();
        double batch_time_ms = (batch_end - batch_start) * 1000.0;

        /* Update running statistics */
        running_sum += batch_sum;
        running_sum_sq += batch_sum_sq;
        n_processed += batch_size;

        /* Compute estimate: I ≈ V * (1/N) * Σ f(x_i), V = 1.0 for [0,1]^2 */
        double estimate = running_sum / (double)n_processed;

        /* Compute variance of the estimate */
        double mean_f = running_sum / (double)n_processed;
        double mean_f_sq = running_sum_sq / (double)n_processed;
        double var_f = mean_f_sq - mean_f * mean_f;
        double var_estimate = var_f / (double)n_processed;

        /* Write checkpoint to file */
        fprintf(fp, "%d,%lld,%.15f,%.15e,%.3f\n",
                batch + 1, n_processed, estimate, var_estimate, batch_time_ms);

        printf("  Checkpoint %2d: %lld samples, estimate = %.10f, "
               "variance = %.4e, time = %.1f ms\n",
               batch + 1, n_processed, estimate, var_estimate, batch_time_ms);
    }

    double total_end = omp_get_wtime();
    double total_time_ms = (total_end - total_start) * 1000.0;

    printf("\nFinal estimate: %.10f\n", running_sum / (double)n_processed);
    printf("Total time:     %.1f ms\n", total_time_ms);
    printf("Throughput:     %.1f M samples/sec\n",
           (double)total_samples / total_time_ms / 1000.0);

    fclose(fp);
    printf("Checkpoints saved to: %s\n", output_file);

    return 0;
}
