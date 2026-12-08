"""Copy paper figures into one upload folder, preserving Overleaf filenames."""
from pathlib import Path
from model_calling.paths import OUTPUT_ROOT
import shutil

ROOT = Path(__file__).resolve().parents[1]
UPLOAD_DIR = OUTPUT_ROOT / 'overleaf_figures'
DIMENSIONS_DIR = OUTPUT_ROOT / 'dimensions' / 'run1'
TEMPORAL_DIR = OUTPUT_ROOT / 'temporal' / 'PRISM300_temporal_frontier_20261011' / 'run1'
DIMENSION_FIGURES = (
    'baseline_enhanced_95ci.png', 'heatmap_baseline.png', 'heatmap_enhanced.png',
)
TEMPORAL_FIGURES = {
    'gpt_selected_six.png': 'gpt_selected_six.png',
    'gpt_selected_six.pdf': 'gpt_selected_six.pdf',
    'frontier_additional_relevant.png': 'frontier_additional_relevant.png',
    'frontier_core_seven.png': 'frontier_core_seven.png',
    'gpt_additional_relevant.png': 'gpt_additional_relevant.png',
    'gpt_core_seven.png': 'gpt_core_seven.png',
    'seven_dimension_heatmap.png': 'seven_dimension_heatmap.png',
    # Keep the filename already referenced by the Overleaf manuscript.
    'trust_inducing_generations.png': 'trust_inducing_release_dates.png',
}


def export_figures(*, temporal=None, dimensions=None):
    """Refresh only figures belonging to the supplied analysis output(s)."""
    sources = []
    if dimensions is not None:
        sources.extend((Path(dimensions) / name, name) for name in DIMENSION_FIGURES)
    if temporal is not None:
        sources.extend((Path(temporal) / source, target)
                       for source, target in TEMPORAL_FIGURES.items())
    missing = [str(source) for source, _ in sources if not source.is_file()]
    if missing:
        raise FileNotFoundError('Cannot export missing figures: ' + ', '.join(missing))
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    for source, name in sources:
        destination = UPLOAD_DIR / name
        temporary = destination.with_suffix('.png.tmp')
        shutil.copy2(source, temporary)
        temporary.replace(destination)
    return UPLOAD_DIR


if __name__ == '__main__':
    print(export_figures(temporal=TEMPORAL_DIR, dimensions=DIMENSIONS_DIR))
