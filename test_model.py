# saliency_model/test_model.py

import torch
import torch.nn.functional as F
import os
import numpy as np
from tqdm import tqdm
import argparse
from PIL import Image
import matplotlib.pyplot as plt
from datetime import datetime
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
import cv2
from typing import Dict, List, Tuple
import logging

# Import your model
from model_components import VideoSaliencyModel

# ==================== DAVSOD TEST DATASET LOADER ====================

class DAVSODTestDataset(Dataset):
    """
    DAVSOD Test Dataset Loader for the specific structure:
    DAVSOD/Testing Set/{Normal-25, Difficult-20, Easy-35}/{folders}/{Imgs, GT_object_level}
    """
    
    def __init__(self, root_path: str, image_size: tuple = (224, 224), clip_length: int = 5):
        self.root_path = root_path
        self.image_size = image_size
        self.clip_length = clip_length
        self.clips = []
        self.sequence_info = []  # Store sequence metadata
        
        # Define difficulty levels
        difficulty_folders = {
            'Normal-25': 'Normal',
            'Difficult-20': 'Difficult', 
            'Easy-35': 'Easy'
        }
        
        print(f"Loading DAVSOD test dataset from: {root_path}")
        
        for diff_folder, difficulty_name in difficulty_folders.items():
            diff_path = os.path.join(root_path, diff_folder)
            
            if not os.path.exists(diff_path):
                print(f"Warning: {diff_folder} not found at {diff_path}")
                continue
                
            print(f"Processing {difficulty_name} sequences...")
            
            # Get all sequence folders in this difficulty level
            sequences = sorted([s for s in os.listdir(diff_path) 
                              if os.path.isdir(os.path.join(diff_path, s))])
            
            for seq_name in sequences:
                seq_path = os.path.join(diff_path, seq_name)
                img_dir = os.path.join(seq_path, 'Imgs')
                gt_dir = os.path.join(seq_path, 'GT_object_level')
                
                if not os.path.exists(img_dir) or not os.path.exists(gt_dir):
                    print(f"Warning: Missing Imgs or GT_object_level in {seq_name}")
                    continue
                
                # Get all frames in sequence
                frames = sorted([f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png'))])
                
                if len(frames) < clip_length:
                    print(f"Warning: {seq_name} has only {len(frames)} frames, skipping")
                    continue
                
                # Create clips from this sequence
                for i in range(len(frames) - clip_length + 1):
                    clip_frames = frames[i:i+clip_length]
                    
                    frame_paths = [os.path.join(img_dir, f) for f in clip_frames]
                    gt_paths = [os.path.join(gt_dir, f.replace('.jpg', '.png').replace('.jpeg', '.png')) 
                               for f in clip_frames]
                    
                    # Verify all files exist
                    if all(os.path.exists(p) for p in frame_paths + gt_paths):
                        self.clips.append((frame_paths, gt_paths))
                        
                        # Store metadata
                        middle_idx = clip_length // 2
                        self.sequence_info.append({
                            'difficulty': difficulty_name,
                            'sequence': seq_name,
                            'clip_start': i,
                            'target_frame': clip_frames[middle_idx]
                        })
        
        print(f"Loaded {len(self.clips)} clips from DAVSOD test set")
        print(f"Difficulty distribution: {self._get_difficulty_distribution()}")
        
        # Setup transforms
        self.img_transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        self.gt_transform = transforms.Compose([
            transforms.Resize(self.image_size, interpolation=Image.NEAREST),
            transforms.ToTensor()
        ])
    
    def _get_difficulty_distribution(self) -> Dict[str, int]:
        """Get distribution of clips across difficulty levels."""
        dist = {}
        for info in self.sequence_info:
            diff = info['difficulty']
            dist[diff] = dist.get(diff, 0) + 1
        return dist
    
    def __len__(self):
        return len(self.clips)
    
    def __getitem__(self, idx):
        frame_paths, gt_paths = self.clips[idx]
        
        # Load and transform frames
        clip_frames = []
        clip_gts = []
        original_size = None
        
        for frame_path, gt_path in zip(frame_paths, gt_paths):
            # Load image
            frame = Image.open(frame_path).convert('RGB')
            if original_size is None:
                original_size = frame.size  # (W, H)
            
            # Load ground truth
            gt = Image.open(gt_path).convert('L')
            
            # Apply transforms
            clip_frames.append(self.img_transform(frame))
            clip_gts.append(self.gt_transform(gt))
        
        # Stack to tensors
        clip_tensor = torch.stack(clip_frames, dim=0)  # [T, C, H, W]
        gt_tensor = torch.stack(clip_gts, dim=0)      # [T, 1, H, W]
        
        # Return middle frame GT as target (standard for video saliency)
        middle_idx = self.clip_length // 2
        target_gt = gt_tensor[middle_idx]
        
        return clip_tensor, target_gt, self.sequence_info[idx], original_size

# ==================== EVALUATION METRICS ====================

def calculate_max_f_measure(pred: np.ndarray, gt: np.ndarray, num_thresholds: int = 255) -> Dict[str, float]:
    """Calculate maximum F-measure across thresholds."""
    gt_binary = (gt > 0.5).astype(np.float32)
    
    if gt_binary.sum() == 0:
        return {'max_f': 0.0, 'precision': 0.0, 'recall': 0.0, 'threshold': 0.0}
    
    thresholds = np.linspace(0, 1, num_thresholds)
    f_measures = []
    precisions = []
    recalls = []
    
    for threshold in thresholds:
        pred_binary = (pred >= threshold).astype(np.float32)
        
        tp = np.sum(pred_binary * gt_binary)
        fp = np.sum(pred_binary * (1 - gt_binary))
        fn = np.sum((1 - pred_binary) * gt_binary)
        
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f_measure = 2 * precision * recall / (precision + recall + 1e-8)
        
        f_measures.append(f_measure)
        precisions.append(precision)
        recalls.append(recall)
    
    max_idx = np.argmax(f_measures)
    
    return {
        'max_f': f_measures[max_idx],
        'precision': precisions[max_idx],
        'recall': recalls[max_idx],
        'threshold': thresholds[max_idx]
    }

def calculate_s_measure(pred: np.ndarray, gt: np.ndarray, alpha: float = 0.5) -> float:
    """Calculate S-measure (Structure measure)."""
    gt_binary = (gt > 0.5).astype(np.float32)
    
    # Object-aware structural similarity
    object_score = _calculate_object_score(pred, gt_binary)
    
    # Region-aware structural similarity  
    region_score = _calculate_region_score(pred, gt_binary)
    
    # Combine scores
    s_measure = alpha * object_score + (1 - alpha) * region_score
    
    return s_measure

def _calculate_object_score(pred: np.ndarray, gt: np.ndarray) -> float:
    """Calculate object-aware structural similarity."""
    if gt.sum() == 0:
        return 0.0
    
    # Foreground and background scores
    fg_pred = pred * gt
    bg_pred = pred * (1 - gt)
    
    if gt.sum() > 0:
        fg_score = np.sum(fg_pred) / np.sum(gt)
    else:
        fg_score = 0.0
    
    bg_gt = 1 - gt
    if bg_gt.sum() > 0:
        bg_score = 1.0 - np.sum(bg_pred) / np.sum(bg_gt)
    else:
        bg_score = 1.0
    
    return (fg_score + bg_score) / 2.0

def _calculate_region_score(pred: np.ndarray, gt: np.ndarray) -> float:
    """Calculate region-aware structural similarity."""
    h, w = gt.shape
    y_indices, x_indices = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    
    # Calculate centroids
    if gt.sum() > 0:
        gt_centroid_x = np.sum(x_indices * gt) / np.sum(gt)
        gt_centroid_y = np.sum(y_indices * gt) / np.sum(gt)
    else:
        gt_centroid_x, gt_centroid_y = w / 2, h / 2
    
    if pred.sum() > 0:
        pred_centroid_x = np.sum(x_indices * pred) / np.sum(pred)
        pred_centroid_y = np.sum(y_indices * pred) / np.sum(pred)
    else:
        pred_centroid_x, pred_centroid_y = w / 2, h / 2
    
    # Calculate normalized distance
    centroid_distance = np.sqrt(
        (gt_centroid_x - pred_centroid_x) ** 2 + 
        (gt_centroid_y - pred_centroid_y) ** 2
    )
    diagonal_length = np.sqrt(w ** 2 + h ** 2)
    normalized_distance = centroid_distance / diagonal_length
    
    return np.clip(1.0 - normalized_distance, 0.0, 1.0)

def calculate_mae(pred: np.ndarray, gt: np.ndarray) -> float:
    """Calculate Mean Absolute Error."""
    return np.mean(np.abs(pred - gt))

def evaluate_prediction(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    """Comprehensive evaluation of a single prediction."""
    # Ensure inputs are in [0, 1] range
    pred = np.clip(pred, 0, 1)
    gt = np.clip(gt, 0, 1)
    
    # Calculate metrics
    mae = calculate_mae(pred, gt)
    max_f_results = calculate_max_f_measure(pred, gt)
    s_measure = calculate_s_measure(pred, gt)
    
    return {
        'mae': mae,
        'max_f': max_f_results['max_f'],
        's_measure': s_measure,
        'precision': max_f_results['precision'],
        'recall': max_f_results['recall']
    }

# ==================== MAIN TEST FUNCTION ====================

class AverageMeter:
    """Computes and stores the average and current value."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count != 0 else 0

def test_context_model_davsod():
    """Test the context model on DAVSOD test dataset."""
    
    # Configuration
    DATA_ROOT = "./dataset/DAVSOD/Testing Set"  # Update this path
    CHECKPOINT_PATH = "./checkpoints/context_best.pth"
    OUTPUT_DIR = "./predictions"
    BATCH_SIZE = 4
    SAVE_PREDICTIONS = True
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("=" * 60)
    print("TESTING CONTEXT MODEL ON DAVSOD TEST SET")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"Data root: {DATA_ROOT}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Output dir: {OUTPUT_DIR}")
    print()
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Check if checkpoint exists
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"ERROR: Checkpoint not found at {CHECKPOINT_PATH}")
        return
    
    # Check if data directory exists
    if not os.path.exists(DATA_ROOT):
        print(f"ERROR: Data directory not found at {DATA_ROOT}")
        return
    
    # Load model
    print("Loading model...")
    model = VideoSaliencyModel(mode='context').to(DEVICE)
    
    try:
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            epoch = checkpoint.get('epoch', 'Unknown')
            print(f"Loaded checkpoint from epoch {epoch}")
        else:
            model.load_state_dict(checkpoint)
            print("Loaded checkpoint (legacy format)")
    except Exception as e:
        print(f"ERROR loading checkpoint: {e}")
        return
    
    model.eval()
    print("Model loaded successfully!")
    print()
    
    # Create dataset and dataloader
    print("Loading DAVSOD test dataset...")
    test_dataset = DAVSODTestDataset(DATA_ROOT, image_size=(224, 224), clip_length=5)
    
    if len(test_dataset) == 0:
        print("ERROR: No test clips found. Check dataset structure.")
        return
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        num_workers=4
    )
    
    print(f"Created test loader with {len(test_dataset)} clips")
    print()
    
    # Initialize metrics
    mae_meter = AverageMeter()
    max_f_meter = AverageMeter()
    s_measure_meter = AverageMeter()
    precision_meter = AverageMeter()
    recall_meter = AverageMeter()
    
    # Difficulty-specific metrics
    difficulty_metrics = {
        'Normal': {'mae': AverageMeter(), 'max_f': AverageMeter(), 's_measure': AverageMeter()},
        'Easy': {'mae': AverageMeter(), 'max_f': AverageMeter(), 's_measure': AverageMeter()},
        'Difficult': {'mae': AverageMeter(), 'max_f': AverageMeter(), 's_measure': AverageMeter()}
    }
    
    print("Running inference...")
    
    all_predictions = []
    all_ground_truths = []
    all_sequence_info = []
    
    with torch.no_grad():
        for batch_idx, (clips, targets, seq_info, original_sizes) in enumerate(tqdm(test_loader, desc="Testing")):
            clips = clips.to(DEVICE)
            targets = targets.to(DEVICE)
            
            # Forward pass
            outputs = model(clips)
            
            # Get final saliency output
            if 'saliency' in outputs:
                saliency_logits = outputs['saliency']
            else:
                saliency_logits = outputs['saliency_logits']
            
            # Convert to probabilities
            saliency_probs = torch.sigmoid(saliency_logits)
            
            # Process each sample in batch
            for i in range(saliency_probs.size(0)):
                pred = saliency_probs[i].squeeze().cpu().numpy()
                gt = targets[i].squeeze().cpu().numpy()
                info = seq_info[i] if isinstance(seq_info, list) else {
                    'difficulty': seq_info['difficulty'][i],
                    'sequence': seq_info['sequence'][i],
                    'target_frame': seq_info['target_frame'][i]
                }
                
                # Calculate metrics
                metrics = evaluate_prediction(pred, gt)
                
                # Update overall metrics
                mae_meter.update(metrics['mae'])
                max_f_meter.update(metrics['max_f'])
                s_measure_meter.update(metrics['s_measure'])
                precision_meter.update(metrics['precision'])
                recall_meter.update(metrics['recall'])
                
                # Update difficulty-specific metrics
                difficulty = info['difficulty']
                if difficulty in difficulty_metrics:
                    difficulty_metrics[difficulty]['mae'].update(metrics['mae'])
                    difficulty_metrics[difficulty]['max_f'].update(metrics['max_f'])
                    difficulty_metrics[difficulty]['s_measure'].update(metrics['s_measure'])
                
                # Store for potential saving
                if SAVE_PREDICTIONS:
                    all_predictions.append(pred)
                    all_ground_truths.append(gt)
                    all_sequence_info.append(info)
    
    # Print results
    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS ON DAVSOD TEST SET")
    print("=" * 60)
    
    # Overall results
    print("OVERALL RESULTS:")
    print(f"Max F-measure ↑: {max_f_meter.avg:.4f}")
    print(f"S-measure ↑:     {s_measure_meter.avg:.4f}")
    print(f"MAE ↓:           {mae_meter.avg:.4f}")
    print(f"Precision:       {precision_meter.avg:.4f}")
    print(f"Recall:          {recall_meter.avg:.4f}")
    print(f"Total Samples:   {mae_meter.count}")
    print()
    
    # Detailed results by difficulty
    print("DETAILED RESULTS BY DIFFICULTY LEVEL:")
    print("=" * 60)
    
    for diff_name in ['Normal', 'Easy', 'Difficult']:
        if diff_name in difficulty_metrics and difficulty_metrics[diff_name]['mae'].count > 0:
            meters = difficulty_metrics[diff_name]
            print(f"{diff_name.upper()} DIFFICULTY:")
            print(f"  Max F-measure ↑: {meters['max_f'].avg:.4f}")
            print(f"  S-measure ↑:     {meters['s_measure'].avg:.4f}")
            print(f"  MAE ↓:           {meters['mae'].avg:.4f}")
            print(f"  Sample Count:    {meters['mae'].count}")
            print("-" * 40)
        else:
            print(f"{diff_name.upper()} DIFFICULTY:")
            print(f"  No samples found for this difficulty level")
            print("-" * 40)
    
    # Summary comparison table
    print("\nSUMMARY TABLE:")
    print("=" * 60)
    print(f"{'Difficulty':<12} {'Max F ↑':<10} {'S ↑':<10} {'MAE ↓':<10} {'Samples':<10}")
    print("-" * 60)
    
    # Overall row
    print(f"{'Overall':<12} {max_f_meter.avg:<10.4f} {s_measure_meter.avg:<10.4f} {mae_meter.avg:<10.4f} {mae_meter.count:<10}")
    
    # Individual difficulty rows
    for diff_name in ['Normal', 'Easy', 'Difficult']:
        if diff_name in difficulty_metrics and difficulty_metrics[diff_name]['mae'].count > 0:
            meters = difficulty_metrics[diff_name]
            print(f"{diff_name:<12} {meters['max_f'].avg:<10.4f} {meters['s_measure'].avg:<10.4f} {meters['mae'].avg:<10.4f} {meters['mae'].count:<10}")
        else:
            print(f"{diff_name:<12} {'N/A':<10} {'N/A':<10} {'N/A':<10} {'0':<10}")
    
    print("=" * 60)
    
    # Save detailed results
    results_file = os.path.join(OUTPUT_DIR, f"benchmark_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
    with open(results_file, 'w') as f:
        f.write("DAVSOD Test Set Benchmark Results\n")
        f.write("=" * 50 + "\n\n")
        
        # Overall results
        f.write("OVERALL RESULTS:\n")
        f.write(f"Max F-measure ↑: {max_f_meter.avg:.4f}\n")
        f.write(f"S-measure ↑:     {s_measure_meter.avg:.4f}\n")
        f.write(f"MAE ↓:           {mae_meter.avg:.4f}\n")
        f.write(f"Precision:       {precision_meter.avg:.4f}\n")
        f.write(f"Recall:          {recall_meter.avg:.4f}\n")
        f.write(f"Total Samples:   {mae_meter.count}\n\n")
        
        # Detailed results by difficulty
        f.write("DETAILED RESULTS BY DIFFICULTY LEVEL:\n")
        f.write("=" * 50 + "\n\n")
        
        for diff_name in ['Normal', 'Easy', 'Difficult']:
            if diff_name in difficulty_metrics and difficulty_metrics[diff_name]['mae'].count > 0:
                meters = difficulty_metrics[diff_name]
                f.write(f"{diff_name.upper()} DIFFICULTY:\n")
                f.write(f"  Max F-measure ↑: {meters['max_f'].avg:.4f}\n")
                f.write(f"  S-measure ↑:     {meters['s_measure'].avg:.4f}\n")
                f.write(f"  MAE ↓:           {meters['mae'].avg:.4f}\n")
                f.write(f"  Sample Count:    {meters['mae'].count}\n")
                f.write("-" * 30 + "\n\n")
            else:
                f.write(f"{diff_name.upper()} DIFFICULTY:\n")
                f.write(f"  No samples found for this difficulty level\n")
                f.write("-" * 30 + "\n\n")
        
        # Summary table
        f.write("SUMMARY TABLE:\n")
        f.write("=" * 50 + "\n")
        f.write(f"{'Difficulty':<12} {'Max F ↑':<10} {'S ↑':<10} {'MAE ↓':<10} {'Samples':<10}\n")
        f.write("-" * 50 + "\n")
        
        # Overall
        f.write(f"{'Overall':<12} {max_f_meter.avg:<10.4f} {s_measure_meter.avg:<10.4f} {mae_meter.avg:<10.4f} {mae_meter.count:<10}\n")
        
        # Individual difficulties
        for diff_name in ['Normal', 'Easy', 'Difficult']:
            if diff_name in difficulty_metrics and difficulty_metrics[diff_name]['mae'].count > 0:
                meters = difficulty_metrics[diff_name]
                f.write(f"{diff_name:<12} {meters['max_f'].avg:<10.4f} {meters['s_measure'].avg:<10.4f} {meters['mae'].avg:<10.4f} {meters['mae'].count:<10}\n")
            else:
                f.write(f"{diff_name:<12} {'N/A':<10} {'N/A':<10} {'N/A':<10} {'0':<10}\n")
        
        f.write("=" * 50 + "\n")
    
    print(f"\nDetailed results saved to: {results_file}")
    
    # Save sample predictions if requested
    if SAVE_PREDICTIONS and all_predictions:
        print("Saving sample predictions...")
        save_sample_predictions(all_predictions[:20], all_ground_truths[:20], 
                               all_sequence_info[:20], OUTPUT_DIR)
    
    print("\nTesting completed!")

def save_sample_predictions(predictions: List[np.ndarray], ground_truths: List[np.ndarray], 
                           sequence_info: List[Dict], output_dir: str, num_samples: int = 20):
    """Save sample predictions for visual inspection."""
    
    num_samples = min(num_samples, len(predictions))
    
    fig, axes = plt.subplots(3, num_samples, figsize=(2*num_samples, 6))
    if num_samples == 1:
        axes = axes.reshape(-1, 1)
    
    for i in range(num_samples):
        pred = predictions[i]
        gt = ground_truths[i]
        info = sequence_info[i]
        
        # Prediction
        axes[0, i].imshow(pred, cmap='gray', vmin=0, vmax=1)
        axes[0, i].set_title(f'{info["sequence"]}\n{info["difficulty"]}', fontsize=8)
        axes[0, i].axis('off')
        
        # Ground truth
        axes[1, i].imshow(gt, cmap='gray', vmin=0, vmax=1)
        axes[1, i].set_title('Ground Truth', fontsize=8)
        axes[1, i].axis('off')
        
        # Difference
        diff = np.abs(pred - gt)
        axes[2, i].imshow(diff, cmap='coolwarm', vmin=0, vmax=1)
        axes[2, i].set_title('Difference', fontsize=8)
        axes[2, i].axis('off')
    
    plt.tight_layout()
    sample_file = os.path.join(output_dir, 'sample_predictions.png')
    plt.savefig(sample_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Sample predictions saved to: {sample_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Test Context Model on DAVSOD')
    parser.add_argument('--data_root', type=str, default='./dataset/DAVSOD/Testing Set',
                        help='Path to DAVSOD Testing Set directory')
    parser.add_argument('--checkpoint', type=str, default='./checkpoints/context_best.pth',
                        help='Path to trained model checkpoint')
    parser.add_argument('--output_dir', type=str, default='./test_results',
                        help='Directory to save test results')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size for testing')
    parser.add_argument('--save_predictions', action='store_true',
                        help='Save sample predictions')
    
    args = parser.parse_args()
    
    # Update global variables with command line arguments
    globals()['DATA_ROOT'] = args.data_root
    globals()['CHECKPOINT_PATH'] = args.checkpoint
    globals()['OUTPUT_DIR'] = args.output_dir
    globals()['BATCH_SIZE'] = args.batch_size
    globals()['SAVE_PREDICTIONS'] = args.save_predictions
    
    test_context_model_davsod()