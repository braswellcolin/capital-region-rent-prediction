"""Train the final model and save all results and figures."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))


def clear_results():
    """Clear only this project's results folder before generating new outputs."""
    import shutil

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
    print('Clearing old results...', flush=True)
    output = clear_results()
    from raw_clip import rebuild
    rebuilt = rebuild(output)
    os.environ['RENT_PHOTO_FEATURES'] = str(rebuilt)
    os.environ['RENT_CLIP_DATA'] = str(output / 'clip')
    print('Loading project data and model code...', flush=True)
    from final_pipeline import evaluate, learning_curve
    from report_figures import generate

    print('Training and testing the final model...', flush=True)
    homes, models = evaluate(output)
    print('Testing different training dataset sizes...', flush=True)
    learning_curve(output, homes, models)
    print('Creating report figures...', flush=True)
    generate(output)
    print(f'Finished. Results saved in {output}', flush=True)


if __name__ == '__main__':
    main()
