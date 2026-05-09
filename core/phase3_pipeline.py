import os
import csv
import multiprocessing as mp
from datetime import datetime

from config import settings
from core.logger import get_logger, Timer
from core.critical_line_scanner import CriticalLineScanner
from core.zero_refiner import ZeroRefiner
from analysis.spacing_analyzer import SpacingAnalyzer

# Ensure required directories exist
os.makedirs(settings.BATCH_DIR, exist_ok=True)
os.makedirs(settings.CHECKPOINT_DIR, exist_ok=True)
os.makedirs(settings.EXPERIMENTS_DIR, exist_ok=True)

logger = get_logger('phase3', experiment_id=None)

def batch_ranges():
    """Generate (start, end) tuples for each batch based on BATCH_WIDTH.
    The final batch may be shorter if SCAN_END is not a multiple of BATCH_WIDTH.
    """
    start = settings.SCAN_START
    while start < settings.SCAN_END:
        end = min(start + settings.BATCH_WIDTH, settings.SCAN_END)
        yield (start, end)
        start = end

def process_batch(batch_id, start_t, end_t):
    batch_logger = get_logger('batch', experiment_id=f'batch_{batch_id}')
    batch_logger.info(f"Processing batch {batch_id}: [{start_t}, {end_t})")

    # Checkpoint – skip if already done
    checkpoint_path = os.path.join(settings.CHECKPOINT_DIR, f'batch_{batch_id}.done')
    if os.path.exists(checkpoint_path):
        batch_logger.info('Checkpoint found – skipping batch')
        return []

    scanner = CriticalLineScanner(
        start=start_t,
        end=end_t,
        points_per_batch=settings.POINTS_PER_BATCH,
        dps=settings.SCAN_DPS,
        logger=batch_logger,
    )
    sign_changes = scanner.scan()
    batch_logger.info(f"Detected {len(sign_changes)} sign‑change intervals")

    refiner = ZeroRefiner(dps=settings.REFINE_DPS, logger=batch_logger)
    refined = []
    for a, b in sign_changes:
        try:
            root = refiner.refine_interval(a, b)
            refined.append(root)
        except Exception as e:
            batch_logger.warning(f"Refinement failed for interval [{a}, {b}]: {e}")

    # Write batch CSV (t, root) – use format_float for reproducibility
    batch_csv = os.path.join(settings.BATCH_DIR, f'batch_{batch_id}.csv')
    with open(batch_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['t'])
        for t in refined:
            writer.writerow([settings.format_float(t)])
    batch_logger.info(f"Wrote {len(refined)} refined zeros to {batch_csv}")

    # Create checkpoint file (empty marker)
    open(checkpoint_path, 'w').close()
    return refined

def aggregate_batches():
    """Collect all batch CSVs, deduplicate, sort, and write master dataset.
    Results are stored in settings.ZERO_DATASET.
    """
    all_zeros = []
    for fname in os.listdir(settings.BATCH_DIR):
        if not fname.lower().endswith('.csv'):
            continue
        with open(os.path.join(settings.BATCH_DIR, fname), 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    t = float(row['t'])
                    all_zeros.append(t)
                except ValueError:
                    continue
    # Deduplicate to 12‑digit precision (consistent with format_float)
    uniq = sorted({round(t, 12) for t in all_zeros})
    with open(settings.ZERO_DATASET, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['t'])
        for t in uniq:
            writer.writerow([settings.format_float(t)])
    logger.info(f'Aggregated {len(uniq)} unique zeros into {settings.ZERO_DATASET}')
    return uniq

def run_experiment():
    start_time = datetime.utcnow().isoformat(timespec='seconds')
    exp_id = f"EXP_{datetime.now().strftime('%Y%m%d_%H%M%S')}_phase3"
    exp_dir = os.path.join(settings.EXPERIMENTS_DIR, exp_id)
    os.makedirs(exp_dir, exist_ok=True)

    # Attach experiment ID to logger for detailed file logs
    experiment_logger = get_logger('phase3', experiment_id=exp_id)
    experiment_logger.info('=== Phase 3 pipeline started ===')
    experiment_logger.info(f'Start time: {start_time}')

    # Parallel batch processing
    batches = list(batch_ranges())
    experiment_logger.info(f'Generated {len(batches)} batches')
    with mp.Pool(settings.NUM_WORKERS) as pool:
        results = []
        for idx, (s, e) in enumerate(batches):
            # schedule each batch for processing
            results.append(pool.apply_async(process_batch, args=(idx, s, e)))
        # Wait for all batches to finish and collect results
        refined_all = []
        for r in results:
            refined_all.extend(r.get())

    experiment_logger.info(f'Total refined zeros from all batches: {len(refined_all)}')

    # Aggregate
    master_zeros = aggregate_batches()

    # Spacing analysis (GUE comparison)
    analyzer = SpacingAnalyzer(master_zeros)
    spacing_plot_path = os.path.join(exp_dir, 'spacing_histogram.png')
    ks_result = analyzer.plot_spacing_histogram(save_path=spacing_plot_path)
    experiment_logger.info(f'Spacing histogram saved to {spacing_plot_path}')
    experiment_logger.info(f'KS test against GUE: statistic={ks_result.statistic:.4f}, p-value={ks_result.pvalue:.4g}')

    experiment_logger.info('=== Phase 3 pipeline finished ===')

if __name__ == '__main__':
    with Timer('Phase 3 total runtime', logger):
        run_experiment()
