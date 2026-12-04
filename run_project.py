"""Train the final model and save all results and figures."""
import os
# Limit numerical libraries to one thread to avoid CPU oversubscription.
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import sys
from pathlib import Path

# Find project files relative to this script, regardless of the CMD working folder.
ROOT = Path(__file__).resolve().parent
# Make the project's modules available for imports below.
sys.path.insert(0, str(ROOT / 'src'))


def clear_results():
    """Clear only this project's results folder before generating new outputs."""
    import shutil

    # Check the destination before deleting any previous outputs.
    project = ROOT.resolve()
    output = project / 'results'
    if output.is_symlink() or output.is_junction():
        raise RuntimeError('Results must be a normal folder, not a link.')
    if output.resolve() != project / 'results':
        raise RuntimeError('Refusing to clear a folder outside this project.')
    output.mkdir(exist_ok=True)
    for item in output.iterdir():
        # Remove links themselves without following them to other folders.
        if item.is_symlink():
            item.unlink()
        elif item.is_junction():
            item.rmdir()
        else:
            if not item.resolve().is_relative_to(output.resolve()):
                raise RuntimeError('Refusing to delete outside results.')
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()
    return output


def main():
    # Start with an empty output folder so old and new results are not mixed.
    print('Clearing old results...', flush=True)
    output = clear_results()
    # Download missing source data from Drive and compute fresh CLIP photo features.
    from raw_clip import rebuild
    rebuilt = rebuild(output)
    # Tell the data loader and plotting code where this run's new features are saved.
    os.environ['RENT_PHOTO_FEATURES'] = str(rebuilt)
    os.environ['RENT_CLIP_DATA'] = str(output / 'clip')
    print('Loading project data and model code...', flush=True)
    from final_pipeline import evaluate, learning_curve
    from report_figures import generate

    # Select model settings inside each training fold, then evaluate held-out homes.
    print('Training and testing the final model...', flush=True)
    homes, models = evaluate(output)
    # Repeat evaluation with smaller training sets while keeping the same test homes.
    print('Testing different training dataset sizes...', flush=True)
    learning_curve(output, homes, models)
    # Turn the newly generated predictions and metrics into the report figures.
    print('Creating report figures...', flush=True)
    generate(output)
    print(f'Finished. Results saved in {output}', flush=True)


# Execute the workflow only when this file is run directly.
if __name__ == '__main__':
    main()
