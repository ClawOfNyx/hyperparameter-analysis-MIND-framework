import os
import sys
from torch.utils.data import DataLoader, Subset
import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
import datetime
from dataset import TrainDataset
import json
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from sklearn.model_selection import StratifiedKFold
import random
import time

def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     np.random.seed(seed)
     random.seed(seed)
     torch.backends.cudnn.deterministic = True

setup_seed(0)


def binary_eval(predy, testy):
    """Calculate accuracy, precision, recall, and F1-score"""
    acc = accuracy_score(testy, predy)
    precision, recall, f1, _ = precision_recall_fscore_support(
        testy, predy, average='binary', zero_division=0
    )
    return acc, precision, recall, f1


def print_detailed_metrics(predy, testy, phase="TRAIN"):
    """Print detailed classification metrics"""
    print(f"\n{phase} Classification Report:")
    print(classification_report(testy, predy, target_names=['Correct', 'Hallucination'], zero_division=0))


class GPUMemoryMonitor:
    """Monitor GPU memory usage during inference"""
    def __init__(self, device):
        self.device = device
        self.peak_memory = 0
        self.cuda_available = torch.cuda.is_available() and 'cuda' in str(device)
        
    def reset(self):
        """Reset peak memory counter"""
        if self.cuda_available:
            torch.cuda.reset_peak_memory_stats(self.device)
        self.peak_memory = 0
    
    def get_current_memory_mb(self):
        """Get current GPU memory usage in MB"""
        if self.cuda_available:
            return torch.cuda.memory_allocated(self.device) / 1024 / 1024
        return 0
    
    def get_peak_memory_mb(self):
        """Get peak GPU memory usage in MB"""
        if self.cuda_available:
            return torch.cuda.max_memory_allocated(self.device) / 1024 / 1024
        return 0
    
    def update_peak(self):
        """Update peak memory tracking"""
        if self.cuda_available:
            current_peak = self.get_peak_memory_mb()
            self.peak_memory = max(self.peak_memory, current_peak)


class LatencyProfiler:
    """Profile inference latency with detailed statistics"""
    def __init__(self):
        self.latencies = []
        self.batch_sizes = []
        
    def add_measurement(self, latency_ms, batch_size=1):
        """Add a latency measurement"""
        self.latencies.append(latency_ms)
        self.batch_sizes.append(batch_size)
    
    def get_statistics(self):
        """Calculate latency statistics"""
        if not self.latencies:
            return {}
        
        latencies = np.array(self.latencies)
        per_sample_latencies = [lat / bs for lat, bs in zip(self.latencies, self.batch_sizes)]
        
        return {
            'mean_ms': np.mean(latencies),
            'median_ms': np.median(latencies),
            'std_ms': np.std(latencies),
            'min_ms': np.min(latencies),
            'max_ms': np.max(latencies),
            'p95_ms': np.percentile(latencies, 95),
            'p99_ms': np.percentile(latencies, 99),
            'per_sample_mean_ms': np.mean(per_sample_latencies),
            'per_sample_median_ms': np.median(per_sample_latencies),
            'total_samples': sum(self.batch_sizes),
            'total_batches': len(self.latencies)
        }
    
    def reset(self):
        """Reset all measurements"""
        self.latencies = []
        self.batch_sizes = []
    
    def print_statistics(self, phase="Inference"):
        """Print formatted latency statistics"""
        stats = self.get_statistics()
        if not stats:
            print(f"No {phase} latency data collected")
            return
        
        print(f"\n{'='*60}")
        print(f"{phase} Latency Statistics")
        print(f"{'='*60}")
        print(f"Total Samples: {stats['total_samples']}")
        print(f"Total Batches: {stats['total_batches']}")
        print(f"\nBatch Latency:")
        print(f"  Mean:   {stats['mean_ms']:.3f} ms")
        print(f"  Median: {stats['median_ms']:.3f} ms")
        print(f"  Std:    {stats['std_ms']:.3f} ms")
        print(f"  Min:    {stats['min_ms']:.3f} ms")
        print(f"  Max:    {stats['max_ms']:.3f} ms")
        print(f"  P95:    {stats['p95_ms']:.3f} ms")
        print(f"  P99:    {stats['p99_ms']:.3f} ms")
        print(f"\nPer-Sample Latency:")
        print(f"  Mean:   {stats['per_sample_mean_ms']:.3f} ms")
        print(f"  Median: {stats['per_sample_median_ms']:.3f} ms")
        print(f"  Throughput: {1000.0 / stats['per_sample_mean_ms']:.1f} samples/sec")
        print(f"{'='*60}\n")
    

def get_data(root_path, data_model, hd_model, type_="train"):
    
    hd = json.load(open(os.path.join(root_path, data_model, f"last_token_mean_{type_}.json"), encoding='utf-8'))
    hd3 = json.load(open(os.path.join(root_path, data_model, f"last_mean_{type_}.json"), encoding='utf-8'))
    
    halu_hd = []
    right_hd = []
    halu_hd3 = []
    right_hd3 = []

    nan_count = 0
    for hs, hs3 in zip(hd, hd3):
        for h in hs["hallu"]:
            if any(np.isnan(x) or np.isinf(x) for x in h):
                nan_count += 1
                continue
            halu_hd.append(h)
        
        for h3 in hs3["hallu"]:
            if any(np.isnan(x) or np.isinf(x) for x in h3):
                continue
            halu_hd3.append(h3)
        
        if not (any(np.isnan(x) or np.isinf(x) for x in hs["right"]) or 
                any(np.isnan(x) or np.isinf(x) for x in hs3["right"])):
            right_hd.append(hs["right"])
            right_hd3.append(hs3["right"])
    
    if nan_count > 0:
        print(f"[WARNING] Removed {nan_count} samples with NaN/Inf values")

    right_hd = right_hd[:len(halu_hd)]
    right_hd3 = right_hd3[:len(halu_hd)]
    enddata = []
    
    for i in range(len(halu_hd)):
        enddata.append({
            "hd": right_hd[i]+right_hd3[i],
            "label": 0
        })
        enddata.append({
            "hd": halu_hd[i]+halu_hd3[i],
            "label": 1
        })
        
    return enddata
    

class Model():
    def __init__(self, args, path=None):
        self.args = args
        input_size = (4096*2 if "falcon" not in args.model_name else 4544*2) if "7b" in args.model_name else (5120*2 if "13b" in args.model_name else 8192*2)
        
        self.model = nn.Sequential()
        self.model.add_module("dropout1", nn.Dropout(args.dropout))
        self.model.add_module("linear1", nn.Linear(input_size, 64))
        self.model.add_module("relu1", nn.ReLU())
        self.model.add_module("dropout2", nn.Dropout(args.dropout))
        self.model.add_module("linear2", nn.Linear(64, 2))

        if path is not None:
            self.model.load_state_dict(torch.load(path, map_location = "cpu")["model_state_dict"])
        self.model.to(args.device)

        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"[INFO] Model initialized with {total_params:,} parameters")
        
        self.memory_monitor = GPUMemoryMonitor(args.device)
        self.latency_profiler = LatencyProfiler()

    def save(self, metrics, ei, prefix, name):
        """Save model with comprehensive metrics"""
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "valid_acc": metrics['acc'],
            "valid_precision": metrics['precision'],
            "valid_recall": metrics['recall'],
            "valid_f1": metrics['f1'],
            "epoch": ei
        }, prefix + f"{name}_model.pt")
    
    def profile_inference(self, dataloader, phase="Validation"):
        """Profile inference latency and memory usage"""
        self.model.eval()
        self.latency_profiler.reset()
        self.memory_monitor.reset()
        
        predy, testy = [], []
        
        print(f"\n[INFO] Running warmup for {phase} profiling...")
        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                if i >= 3:
                    break
                input_ = batch["input"].to(self.args.device)
                _ = self.model(input_)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        self.memory_monitor.reset()
        
        print(f"[INFO] Starting {phase} profiling...")
        
        with torch.no_grad():
            for step, batch in enumerate(dataloader):
                input_ = batch["input"].to(self.args.device)
                label_ids = torch.LongTensor([k[0] for k in batch["y"].tolist()]).to(self.args.device)
                batch_size = input_.size(0)
                
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                
                start_time = time.perf_counter()
                score = self.model(input_)
                
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                
                end_time = time.perf_counter()
                latency_ms = (end_time - start_time) * 1000
                
                self.latency_profiler.add_measurement(latency_ms, batch_size)
                self.memory_monitor.update_peak()
                
                _, pred = torch.max(score, dim=1)
                testy.extend(label_ids.tolist())
                predy.extend(pred.tolist())
        
        acc, precision, recall, f1 = binary_eval(predy, testy)
        
        self.latency_profiler.print_statistics(phase)
        
        peak_memory = self.memory_monitor.get_peak_memory_mb()
        current_memory = self.memory_monitor.get_current_memory_mb()
        
        print(f"{'='*60}")
        print(f"{phase} GPU Memory Usage")
        print(f"{'='*60}")
        print(f"Current Memory: {current_memory:.2f} MB")
        print(f"Peak Memory:    {peak_memory:.2f} MB")
        print(f"{'='*60}\n")
        
        return {
            'acc': acc,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'latency_stats': self.latency_profiler.get_statistics(),
            'peak_memory_mb': peak_memory,
            'current_memory_mb': current_memory
        }

    def train_single_fold(self, train_loader, val_loader, optim, loss_func, fold_num, prefix):
        """Train a single fold with early stopping"""
        best_f1 = -1
        best_metrics = {}
        best_epoch = 0
        patience_counter = 0
        
        for ei in range(1, self.args.train_epoch + 1):
            # Training
            self.model.train()
            train_loss = 0
            predy, trainy = [], []
            
            for batch in train_loader:
                input_ = batch["input"].to(self.args.device)
                label_ids = torch.LongTensor([k[0] for k in batch["y"].tolist()]).to(self.args.device)
                
                score = self.model(input_)
                _, pred = torch.max(score, dim=1)

                trainy.extend(label_ids.tolist())
                predy.extend(pred.tolist())
                
                loss = loss_func(score, label_ids)
                train_loss += loss.item()
                
                optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optim.step()
            
            train_acc, train_prec, train_rec, train_f1 = binary_eval(predy, trainy)
            avg_train_loss = train_loss / len(train_loader)
            
            # Validation
            self.model.eval()
            predy, validy = [], []
            valid_loss = 0

            with torch.no_grad():
                for batch in val_loader:
                    input_ = batch["input"].to(self.args.device)
                    label_ids = torch.LongTensor([k[0] for k in batch["y"].tolist()]).to(self.args.device)

                    if torch.isnan(input_).any() or torch.isinf(input_).any():
                        continue

                    score = self.model(input_)

                    if torch.isnan(score).any() or torch.isinf(score).any():
                        continue

                    _, pred = torch.max(score, dim=1)
                    validy.extend(label_ids.tolist())
                    predy.extend(pred.tolist())
                    
                    loss = loss_func(score, label_ids)
                    valid_loss += loss.item()

            valid_acc, valid_prec, valid_rec, valid_f1 = binary_eval(predy, validy)
            avg_valid_loss = valid_loss / len(val_loader)
            
            if ei % 10 == 0 or ei <= 5:
                print(f"Fold {fold_num} | Epoch {ei:3d} | Train F1: {train_f1:.4f} | Val F1: {valid_f1:.4f} | Val Loss: {avg_valid_loss:.4f}")

            current_metrics = {
                'acc': valid_acc,
                'precision': valid_prec,
                'recall': valid_rec,
                'f1': valid_f1
            }
            
            # Early stopping with tie-breaking
            should_save = False
            if valid_f1 > best_f1:
                should_save = True
            elif valid_f1 == best_f1 and valid_f1 > 0.95 and avg_valid_loss < best_metrics.get('valid_loss', float('inf')):
                should_save = True
            
            if should_save:
                best_f1 = valid_f1
                best_metrics = current_metrics.copy()
                best_metrics['valid_loss'] = avg_valid_loss
                best_epoch = ei
                patience_counter = 0
                self.save(current_metrics, ei, prefix, f"fold{fold_num}_best")
            else:
                patience_counter += 1
                
                if patience_counter >= self.args.patience:
                    print(f"Fold {fold_num} early stopping at epoch {ei}")
                    break
        
        return best_metrics, best_epoch
        

    def run_cross_validation(self, optim_func):
        """Run k-fold cross-validation"""
        now = datetime.datetime.now()
        prefix = f"{self.args.output_path}/{self.args.model_name}/train_log/"
        if not os.path.exists(prefix):
            os.makedirs(prefix, exist_ok=True)
        
        # Load all data (train + valid combined for CV)
        train_data = get_data(self.args.data_path, self.args.model_name, self.args.model_name, "train")
        valid_data = get_data(self.args.data_path, self.args.model_name, self.args.model_name, "valid")
        all_train_data = train_data + valid_data
        
        # Load separate test data
        test_data = get_data(self.args.data_path, self.args.model_name, self.args.model_name, "test")
        
        print(f"\n{'='*60}")
        print(f"CROSS-VALIDATION SETUP")
        print(f"{'='*60}")
        print(f"Total training data: {len(all_train_data)} samples")
        print(f"Test data: {len(test_data)} samples")
        print(f"K-Folds: {self.args.n_folds}")
        print(f"{'='*60}\n")
        
        # Create dataset for stratified k-fold
        full_dataset = TrainDataset(all_train_data, self.args)
        labels = [item['label'] for item in all_train_data]
        
        # Stratified K-Fold
        skf = StratifiedKFold(n_splits=self.args.n_folds, shuffle=True, random_state=42)
        
        fold_results = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels), 1):
            print(f"\n{'#'*60}")
            print(f"FOLD {fold}/{self.args.n_folds}")
            print(f"{'#'*60}")
            print(f"Train samples: {len(train_idx)} | Val samples: {len(val_idx)}")
            
            # Create data loaders for this fold
            train_subset = Subset(full_dataset, train_idx)
            val_subset = Subset(full_dataset, val_idx)
            
            train_loader = DataLoader(train_subset, batch_size=self.args.batch_size, 
                                     shuffle=True, num_workers=2)
            val_loader = DataLoader(val_subset, batch_size=self.args.batch_size // 2,
                                   shuffle=False, num_workers=2)
            
            # Calculate class weights for this fold
            fold_labels = [labels[i] for i in train_idx]
            n_correct = fold_labels.count(0)
            n_hallu = fold_labels.count(1)
            normedWeights = [1 - (n_correct / len(fold_labels)), 1 - (n_hallu / len(fold_labels))]
            normedWeights = torch.FloatTensor(normedWeights).to(self.args.device)
            loss_func = nn.CrossEntropyLoss(weight=normedWeights).to(self.args.device)
            
            # Reset model for this fold
            self.model.apply(self._reset_weights)
            
            # Create optimizer for this fold
            no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
            named_params = list(self.model.named_parameters())
            optimizer_grouped_parameters = [
                {'params': [p for n, p in named_params if not any(nd in n for nd in no_decay)], 
                 'weight_decay': self.args.wd, 'lr': self.args.lr},
                {'params': [p for n, p in named_params if any(nd in n for nd in no_decay)], 
                 'weight_decay': 0.0, 'lr': self.args.lr}
            ]
            optimizer = optim_func(optimizer_grouped_parameters)
            
            # Train this fold
            best_metrics, best_epoch = self.train_single_fold(
                train_loader, val_loader, optimizer, loss_func, fold, prefix
            )
            
            fold_results.append({
                'fold': fold,
                'best_epoch': best_epoch,
                'metrics': best_metrics
            })
            
            print(f"\nFold {fold} Results:")
            print(f"  Best Epoch: {best_epoch}")
            print(f"  Accuracy:  {best_metrics['acc']:.4f}")
            print(f"  Precision: {best_metrics['precision']:.4f}")
            print(f"  Recall:    {best_metrics['recall']:.4f}")
            print(f"  F1-Score:  {best_metrics['f1']:.4f}")
        
        # Calculate average metrics across folds
        avg_metrics = {
            'acc': np.mean([r['metrics']['acc'] for r in fold_results]),
            'precision': np.mean([r['metrics']['precision'] for r in fold_results]),
            'recall': np.mean([r['metrics']['recall'] for r in fold_results]),
            'f1': np.mean([r['metrics']['f1'] for r in fold_results])
        }
        
        std_metrics = {
            'acc': np.std([r['metrics']['acc'] for r in fold_results]),
            'precision': np.std([r['metrics']['precision'] for r in fold_results]),
            'recall': np.std([r['metrics']['recall'] for r in fold_results]),
            'f1': np.std([r['metrics']['f1'] for r in fold_results])
        }
        
        # Print summary
        print(f"\n{'='*60}")
        print(f"CROSS-VALIDATION SUMMARY")
        print(f"{'='*60}")
        print(f"Average Metrics (Mean ± Std):")
        print(f"  Accuracy:  {avg_metrics['acc']:.4f} ± {std_metrics['acc']:.4f}")
        print(f"  Precision: {avg_metrics['precision']:.4f} ± {std_metrics['precision']:.4f}")
        print(f"  Recall:    {avg_metrics['recall']:.4f} ± {std_metrics['recall']:.4f}")
        print(f"  F1-Score:  {avg_metrics['f1']:.4f} ± {std_metrics['f1']:.4f}")
        print(f"{'='*60}\n")
        
        # Save CV results
        cv_results_file = os.path.join(prefix, "cross_validation_results.txt")
        with open(cv_results_file, 'w') as f:
            f.write("="*60 + "\n")
            f.write("CROSS-VALIDATION RESULTS\n")
            f.write("="*60 + "\n\n")
            
            for result in fold_results:
                f.write(f"Fold {result['fold']}:\n")
                f.write(f"  Best Epoch: {result['best_epoch']}\n")
                f.write(f"  Accuracy:  {result['metrics']['acc']:.4f}\n")
                f.write(f"  Precision: {result['metrics']['precision']:.4f}\n")
                f.write(f"  Recall:    {result['metrics']['recall']:.4f}\n")
                f.write(f"  F1-Score:  {result['metrics']['f1']:.4f}\n\n")
            
            f.write("Average Metrics:\n")
            f.write(f"  Accuracy:  {avg_metrics['acc']:.4f} ± {std_metrics['acc']:.4f}\n")
            f.write(f"  Precision: {avg_metrics['precision']:.4f} ± {std_metrics['precision']:.4f}\n")
            f.write(f"  Recall:    {avg_metrics['recall']:.4f} ± {std_metrics['recall']:.4f}\n")
            f.write(f"  F1-Score:  {avg_metrics['f1']:.4f} ± {std_metrics['f1']:.4f}\n")
        
        # Final evaluation on test set using best fold
        print(f"\n{'='*60}")
        print(f"FINAL TEST SET EVALUATION")
        print(f"{'='*60}\n")
        
        best_fold = max(fold_results, key=lambda x: x['metrics']['f1'])
        print(f"Using model from Fold {best_fold['fold']} (F1: {best_fold['metrics']['f1']:.4f})")
        
        # Load best fold model
        best_model_path = os.path.join(prefix, f"fold{best_fold['fold']}_best_model.pt")
        self.model.load_state_dict(torch.load(best_model_path)["model_state_dict"])
        
        # Test on held-out test set
        test_dataset = TrainDataset(test_data, self.args, typ="valid")
        test_loader = DataLoader(test_dataset, batch_size=self.args.batch_size // 2,
                                shuffle=False, num_workers=2)
        
        # Profile on test set
        print("[INFO] Profiling inference on test set...")
        test_results = self.profile_inference(test_loader, phase="Test Set")
        
        print(f"Test Set Performance:")
        print(f"  Accuracy:  {test_results['acc']:.4f}")
        print(f"  Precision: {test_results['precision']:.4f}")
        print(f"  Recall:    {test_results['recall']:.4f}")
        print(f"  F1-Score:  {test_results['f1']:.4f}")
        
        return avg_metrics, std_metrics, test_results
    
    def _reset_weights(self, m):
        """Reset model weights for new fold"""
        if isinstance(m, nn.Linear):
            m.reset_parameters()

        
        
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="llamabase7b")
    parser.add_argument("--output_path", default="./auto-labeled/output", type=str)
    parser.add_argument("--data_path", default="./auto-labeled/output", type=str)
    
    parser.add_argument("--train_epoch", default=100, type=int, help="Max epochs per fold")
    parser.add_argument("--batch_size", default=8, type=int)
    parser.add_argument("--lr", default=1e-3, type=float)
    parser.add_argument("--wd", default=1e-3, type=float)
    parser.add_argument("--dropout", default=0.5, type=float)
    parser.add_argument("--patience", default=15, type=int)
    parser.add_argument("--device", default="cuda:0", type=str)
    
    # Cross-validation specific
    parser.add_argument("--use_cv", action="store_true", help="Use k-fold cross-validation")
    parser.add_argument("--n_folds", type=int, default=5, help="Number of folds for cross-validation")
    
    args = parser.parse_args()
    
    print(f"[INFO] Arguments: {args}")
    
    model = Model(args)
    
    optim_func = torch.optim.Adam
    
    if args.use_cv:
        print(f"\n[INFO] Running {args.n_folds}-Fold Cross-Validation")
        avg_metrics, std_metrics, test_results = model.run_cross_validation(optim_func)
    else:
        print("\n[INFO] Running standard train/validation split")
        print("[WARNING] Your validation set is very small. Consider using --use_cv flag")        