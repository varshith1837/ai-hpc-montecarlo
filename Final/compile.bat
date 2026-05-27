@echo off
echo ============================================
echo   Compiling OpenMP Monte Carlo (N-Dimensional)
echo ============================================

REM Try GCC first (MinGW)
where gcc >nul 2>&1
if %errorlevel%==0 (
    echo Found GCC, compiling...
    gcc -O2 -fopenmp -o monte_carlo_omp.exe monte_carlo_omp.c -lm
    if %errorlevel%==0 (
        echo Compilation successful with GCC!
        goto done
    ) else (
        echo GCC compilation failed.
    )
)

REM Try MSVC
where cl >nul 2>&1
if %errorlevel%==0 (
    echo Found MSVC, compiling...
    cl /O2 /openmp monte_carlo_omp.c /Fe:monte_carlo_omp.exe
    if %errorlevel%==0 (
        echo Compilation successful with MSVC!
        goto done
    ) else (
        echo MSVC compilation failed.
    )
)

echo ERROR: No C compiler found.
echo Install MinGW-w64 or Visual Studio Build Tools.
exit /b 1

:done
echo.
echo Ready to run: monte_carlo_omp.exe
