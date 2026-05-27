@echo off
REM Compile Monte Carlo OpenMP program
REM Try GCC first (MinGW), fallback to MSVC

echo Compiling monte_carlo_omp.c with OpenMP...

where gcc >nul 2>&1
if %ERRORLEVEL% == 0 (
    echo Using GCC...
    gcc -O2 -fopenmp -o monte_carlo_omp.exe monte_carlo_omp.c -lm
    if %ERRORLEVEL% == 0 (
        echo Compilation successful: monte_carlo_omp.exe
    ) else (
        echo GCC compilation failed!
        exit /b 1
    )
) else (
    where cl >nul 2>&1
    if %ERRORLEVEL% == 0 (
        echo Using MSVC...
        cl /O2 /openmp monte_carlo_omp.c /Fe:monte_carlo_omp.exe
        if %ERRORLEVEL% == 0 (
            echo Compilation successful: monte_carlo_omp.exe
        ) else (
            echo MSVC compilation failed!
            exit /b 1
        )
    ) else (
        echo ERROR: No C compiler found!
        echo Install MinGW-w64 (gcc) or Visual Studio Build Tools (cl)
        exit /b 1
    )
)
