"""
Benchmarking Dashboard — Final Review
=======================================
Generates a self-contained HTML dashboard summarizing all results.
"""

import os
import base64
import numpy as np
from config import SAVE_DIR, CV_RESULTS_FILE, SPEEDUP_FILE


def _img_to_base64(path):
    """Convert image file to base64 string for embedding."""
    if not os.path.exists(path):
        return ""
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')


def generate_dashboard(
    save_dir: str = SAVE_DIR,
    inference_results: dict = None,
    halting_results: dict = None,
    verbose: bool = True,
):
    """Generate a self-contained HTML benchmarking dashboard."""

    # Collect all available images
    images = {}
    img_files = [
        ('convergence_curve.png', 'MC Convergence Curve'),
        ('training_loss.png', 'Training Loss (LSTM vs GRU vs MLP)'),
        ('cv_boxplots.png', 'K-Fold Cross-Validation'),
        ('prediction_comparison.png', 'Prediction Comparison'),
        ('error_distribution.png', 'Error Distribution'),
        ('accuracy_vs_analytical.png', 'Accuracy vs Analytical'),
        ('error_vs_analytical.png', 'Error Scatter Analysis'),
        ('speedup_curves.png', 'Speedup & Efficiency'),
        ('dimension_scaling.png', 'Dimension Scaling'),
        ('dynamic_halting.png', 'Dynamic Halting'),
    ]

    for fname, title in img_files:
        path = os.path.join(save_dir, fname)
        if os.path.exists(path):
            images[title] = _img_to_base64(path)

    # Load CV results if available
    cv_html = ""
    cv_path = os.path.join(save_dir, CV_RESULTS_FILE)
    if os.path.exists(cv_path):
        cv = np.load(cv_path)
        cv_html = """
        <div class="card">
            <h2>Cross-Validation Results (mean ± std)</h2>
            <table>
                <tr><th>Model</th><th>MAE</th><th>RMSE</th></tr>
        """
        for name in ['lstm', 'gru', 'mlp']:
            mae_m = float(cv[f'{name}_mae_mean'])
            mae_s = float(cv[f'{name}_mae_std'])
            rmse_m = float(cv[f'{name}_rmse_mean'])
            rmse_s = float(cv[f'{name}_rmse_std'])
            cv_html += f"<tr><td>{name.upper()}</td>"
            cv_html += f"<td>{mae_m:.8f} ± {mae_s:.8f}</td>"
            cv_html += f"<td>{rmse_m:.8f} ± {rmse_s:.8f}</td></tr>"
        cv_html += "</table></div>"

    # Inference results
    inf_html = ""
    if inference_results:
        r = inference_results
        inf_html = f"""
        <div class="card">
            <h2>Hybrid Inference Results ({r.get('dimensions', 2)}D)</h2>
            <table>
                <tr><th>Method</th><th>Estimate</th><th>Error vs Analytical</th></tr>
                <tr><td>Analytical</td><td>{r['analytical']:.10f}</td><td>—</td></tr>
                <tr><td>Full MC (10M)</td><td>{r['full_mc']:.10f}</td><td>{abs(r['full_mc']-r['analytical']):.2e}</td></tr>
                <tr><td>LSTM</td><td>{r['lstm_prediction']:.10f}</td><td>{abs(r['lstm_prediction']-r['analytical']):.2e}</td></tr>
                <tr><td>GRU</td><td>{r['gru_prediction']:.10f}</td><td>{abs(r['gru_prediction']-r['analytical']):.2e}</td></tr>
                <tr><td>MLP</td><td>{r['mlp_prediction']:.10f}</td><td>{abs(r['mlp_prediction']-r['analytical']):.2e}</td></tr>
                <tr class="highlight"><td>Ensemble</td><td>{r['ensemble_prediction']:.10f}</td><td>{abs(r['ensemble_prediction']-r['analytical']):.2e}</td></tr>
            </table>
        </div>
        """

    # Dynamic halting
    halt_html = ""
    if halting_results:
        h = halting_results
        halt_html = f"""
        <div class="card">
            <h2>Dynamic Confidence-Based Halting</h2>
            <table>
                <tr><td>Halted at Checkpoint</td><td>{h['halt_checkpoint']} / 10</td></tr>
                <tr><td>Samples Used</td><td>{h['samples_used']:,}</td></tr>
                <tr class="highlight"><td>Compute Saved</td><td>{h['compute_saved_pct']:.1f}%</td></tr>
                <tr><td>AI Prediction</td><td>{h['final_ai_prediction']:.10f}</td></tr>
                <tr><td>AI Error</td><td>{h['ai_error']:.2e}</td></tr>
            </table>
        </div>
        """

    # Generate image gallery
    gallery_html = ""
    for title, b64 in images.items():
        gallery_html += f"""
        <div class="card">
            <h2>{title}</h2>
            <img src="data:image/png;base64,{b64}" alt="{title}">
        </div>
        """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI-HPC Benchmarking Dashboard</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: 'Segoe UI', Tahoma, sans-serif;
            background: #0f0f23;
            color: #e0e0e0;
            padding: 20px;
        }}
        h1 {{
            text-align: center;
            font-size: 2em;
            margin: 20px 0;
            color: #00d4ff;
            text-shadow: 0 0 20px rgba(0, 212, 255, 0.3);
        }}
        .subtitle {{
            text-align: center;
            color: #888;
            margin-bottom: 30px;
            font-size: 1.1em;
        }}
        .grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(600px, 1fr));
            gap: 20px;
            max-width: 1400px;
            margin: 0 auto;
        }}
        .card {{
            background: #1a1a2e;
            border-radius: 12px;
            padding: 20px;
            border: 1px solid #333;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
        }}
        .card h2 {{
            color: #00d4ff;
            margin-bottom: 15px;
            font-size: 1.2em;
            border-bottom: 1px solid #333;
            padding-bottom: 8px;
        }}
        .card img {{
            width: 100%;
            border-radius: 8px;
            border: 1px solid #444;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 10px 0;
        }}
        th, td {{
            padding: 10px 12px;
            border: 1px solid #333;
            text-align: left;
        }}
        th {{
            background: #16213e;
            color: #00d4ff;
        }}
        tr:nth-child(even) {{ background: #1e1e3f; }}
        tr.highlight {{ background: #1a3a1a; font-weight: bold; }}
    </style>
</head>
<body>
    <h1>AI-HPC Hybrid Framework — Benchmarking Dashboard</h1>
    <p class="subtitle">Monte Carlo Integration with AI-Based Convergence Prediction</p>
    <div class="grid">
        {inf_html}
        {cv_html}
        {halt_html}
        {gallery_html}
    </div>
</body>
</html>"""

    out_path = os.path.join(save_dir, "dashboard.html")
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(html)

    if verbose:
        print(f"Dashboard saved to: {out_path}")

    return out_path


if __name__ == "__main__":
    generate_dashboard()
