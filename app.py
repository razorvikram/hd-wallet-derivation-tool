import itertools
from mnemonic import Mnemonic
from eth_account import Account
from hdwallet import HDWallet
from hdwallet.cryptocurrencies import EthereumMainnet
import numpy as np
import time
from numba import cuda, jit
import logging
import os
from datetime import datetime, timedelta
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import threading
import sys

# Set up logging
log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = os.path.join(log_dir, f"seed_recovery_{timestamp}.log")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Load BIP39 wordlist dynamically
if getattr(sys, 'frozen', False):
    base_path = sys._MEIPASS
else:
    base_path = os.path.dirname(__file__)
wordlist_path = os.path.join(base_path, "bip39_wordlist.txt")
try:
    with open(wordlist_path, "r") as f:
        content = f.read().replace('"', '').replace(', ', ',').split(',')
        WORDLIST = [word.strip() for word in content if word.strip()]
    if len(WORDLIST) != 2048:
        raise ValueError(f"Expected 2048 words, found {len(WORDLIST)}")
except FileNotFoundError:
    print(f"Error: 'bip39_wordlist.txt' not found at {wordlist_path}")
    logger.error(f"Wordlist file not found at {wordlist_path}")
    exit(1)
except ValueError as e:
    print(f"Error: {e}")
    logger.error(f"Wordlist error: {e}")
    exit(1)

def validate_words(word_dict, dict_name):
    valid_words = set(WORDLIST)
    for pos, words in word_dict.items():
        if isinstance(words, list):
            for word in words:
                if word not in valid_words:
                    raise ValueError(f"Invalid word '{word}' in {dict_name} at position {pos}.")
        else:
            if words not in valid_words:
                raise ValueError(f"Invalid word '{words}' in {dict_name} at position {pos}.")

# CUDA kernel
@cuda.jit
def generate_combinations(combinations, wordlist_indices, fixed_positions, fixed_indices, valid_mnemonics):
    idx = cuda.grid(1)
    if idx < combinations.shape[0]:
        phrase = cuda.local.array(12, dtype=np.int32)
        for i in range(12):
            phrase[i] = -1
        for i in range(fixed_positions.shape[0]):
            pos = fixed_positions[i]
            phrase[pos] = fixed_indices[i]
        var_pos_idx = 0
        for i in range(12):
            if phrase[i] == -1:
                if var_pos_idx < combinations.shape[1]:
                    phrase[i] = combinations[idx, var_pos_idx]
                    var_pos_idx += 1
        valid = True
        for i in range(12):
            if phrase[i] < 0 or phrase[i] >= 2048:
                valid = False
                break
        valid_mnemonics[idx] = 1 if valid else 0

# Process batches
def process_batches(combinations, wordlist_indices, fixed_words, batch_size=3200000):  # Increased by 60%
    total_combinations = len(combinations)
    results = np.zeros(total_combinations, dtype=np.int32)
    fixed_positions = np.array(list(fixed_words.keys()), dtype=np.int32)
    fixed_indices = np.array([v[1] for v in fixed_words.values()], dtype=np.int32)
    
    logger.info(f"Starting batch processing. Total combinations: {total_combinations}")
    
    for start in range(0, total_combinations, batch_size):
        end = min(start + batch_size, total_combinations)
        logger.info(f"Processing batch: {start} to {end}")
        
        batch_combos = combinations[start:end]
        batch_combos_array = np.array(batch_combos, dtype=np.int32)
        batch_valid = np.zeros(len(batch_combos), dtype=np.int32)
        
        threads_per_block = 1024  # Increased from 256
        blocks = (len(batch_combos) + threads_per_block - 1) // threads_per_block
        
        d_batch_combos = cuda.to_device(batch_combos_array)
        d_wordlist_indices = cuda.to_device(wordlist_indices)
        d_fixed_positions = cuda.to_device(fixed_positions)
        d_fixed_indices = cuda.to_device(fixed_indices)
        d_valid = cuda.to_device(batch_valid)
        
        generate_combinations[blocks, threads_per_block](
            d_batch_combos, d_wordlist_indices, d_fixed_positions, d_fixed_indices, d_valid
        )
        
        batch_valid = d_valid.copy_to_host()
        results[start:end] = batch_valid
        cuda.synchronize()
        logger.info(f"Completed batch: {start} to {end}")
    
    return results
    
def get_eth_address(mnemonic):
    mnemo = Mnemonic("english")
    seed = mnemo.to_seed(mnemonic)
    hdwallet = HDWallet(cryptocurrency=EthereumMainnet)
    hdwallet.from_seed(seed.hex())
    hdwallet.from_path("m/44'/60'/0'/0/0")
    private_key = hdwallet.private_key()
    account = Account.from_key(private_key)
    return account.address.lower()

# Custom handler for displaying logs in UI
class TextHandler(logging.Handler):
    def __init__(self, text_widget):
        super().__init__()
        self.text_widget = text_widget

    def emit(self, record):
        msg = self.format(record)
        self.text_widget.config(state='normal')
        self.text_widget.insert(tk.END, msg + '\n')
        self.text_widget.see(tk.END)
        self.text_widget.config(state='disabled')

# UI Class
class SeedRecoveryUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Seed Phrase Recovery - HackMode")
        self.root.attributes('-fullscreen', True)
        self.running = False
        self.paused = False
        self.stopped = False
        self.known_words = {}
        self.options = {}
        self.target_address = ""  # Your Fixed target address
        self.seed_phrases = []
        self.start_time = None

        # Hacker theme colors
        self.bg_color = "#1A1A1A"
        self.fg_color = "#00FF00"
        self.accent_color = "#FF0000"
        self.button_color = "#00008B"
        self.root.configure(bg=self.bg_color)

        # Custom style for ttk widgets
        style = ttk.Style()
        style.theme_use("default")
        style.configure("TFrame", background=self.bg_color)
        style.configure("TLabel", background=self.bg_color, foreground=self.fg_color)
        style.configure("TButton", background=self.bg_color, foreground=self.fg_color)
        style.configure("TEntry", fieldbackground="#333333", foreground=self.fg_color)
        style.configure("TLabelFrame", background=self.bg_color, foreground=self.accent_color, borderwidth=2)
        style.configure("TProgressbar", troughcolor=self.bg_color, background=self.accent_color)

        # Main frame split
        self.main_frame = ttk.PanedWindow(root, orient=tk.HORIZONTAL)
        self.main_frame.pack(fill=tk.BOTH, expand=True)

        self.left_frame = ttk.Frame(self.main_frame)
        self.main_frame.add(self.left_frame, weight=1)
        self.right_frame = ttk.Frame(self.main_frame)
        self.main_frame.add(self.right_frame, weight=3)

        # Left frame content
        self.input_frame = ttk.LabelFrame(self.left_frame, text="")
        self.input_frame.pack(pady=10, padx=10, fill=tk.X)

        ttk.Label(self.input_frame, text="Target Ethereum Address:", justify="left").grid(row=0, column=0, pady=5, padx=5, sticky="w")
        self.target_label = ttk.Label(self.input_frame, text=self.target_address, font=("Courier", 14, "bold"), background="#333333", foreground=self.accent_color, wraplength=500, justify="left")
        self.target_label.grid(row=0, column=1, pady=5, padx=5, sticky="w")

        self.entries = []
        for i in range(12):
            ttk.Label(self.input_frame, text=f"Position {i}:", justify="left").grid(row=i+1, column=0, pady=2, padx=5, sticky="w")
            entry = ttk.Entry(self.input_frame, width=50)
            entry.grid(row=i+1, column=1, pady=2, padx=5, sticky="w")
            self.entries.append(entry)

        ttk.Button(self.input_frame, text="Browse Seed Phrases", command=self.load_seed_file, style="Accent.TButton").grid(row=13, column=0, pady=5, padx=5, sticky="w")
        ttk.Button(self.input_frame, text="Validate Inputs", command=self.validate_inputs, style="Accent.TButton").grid(row=13, column=1, pady=5, padx=5, sticky="w")
        style.configure("Accent.TButton", foreground=self.accent_color)

        self.progress_frame = ttk.LabelFrame(self.left_frame, text="")
        self.progress_frame.pack(pady=10, padx=10, fill=tk.BOTH, expand=True)

        self.progress = ttk.Progressbar(self.progress_frame, length=300, mode='determinate')
        self.progress.pack(pady=10, fill=tk.X)

        self.status_label = ttk.Label(self.progress_frame, text="Status: Not Started", font=("Courier", 16, "bold"))
        self.status_label.pack(pady=5, padx=5)
        self.time_elapsed_label = ttk.Label(self.progress_frame, text="Elapsed: 00:00:00", font=("Courier", 16, "bold"))
        self.time_elapsed_label.pack(pady=5, padx=5)
        self.time_remaining_label = ttk.Label(self.progress_frame, text="Time Remaining: N/A", font=("Courier", 16, "bold"))
        self.time_remaining_label.pack(pady=5, padx=5)
        self.time_est_label = ttk.Label(self.progress_frame, text="Est. Completion: N/A", font=("Courier", 16, "bold"))
        self.time_est_label.pack(pady=5, padx=5)
        self.valid_count_label = ttk.Label(self.progress_frame, text="Valid Phrases: 0", font=("Courier", 16, "bold"))
        self.valid_count_label.pack(pady=5, padx=5)
        self.invalid_count_label = ttk.Label(self.progress_frame, text="Invalid Phrases: 0", font=("Courier", 16, "bold"))
        self.invalid_count_label.pack(pady=5, padx=5)

        self.button_frame_top = ttk.Frame(self.progress_frame)
        self.button_frame_top.pack(side=tk.BOTTOM, fill=tk.X, pady=10)

        self.start_button = ttk.Button(self.button_frame_top, text="Start", command=self.start_processing, state='disabled', style="Accent.TButton")
        self.start_button.pack(side=tk.LEFT, padx=10, pady=5)
        self.pause_button = ttk.Button(self.button_frame_top, text="Pause", command=self.toggle_pause, state='disabled', style="Accent.TButton")
        self.pause_button.pack(side=tk.LEFT, padx=10, pady=5)
        self.stop_button = ttk.Button(self.button_frame_top, text="Stop", command=self.stop_processing, state='disabled', style="Accent.TButton")
        self.stop_button.pack(side=tk.LEFT, padx=10, pady=5)

        self.button_frame_bottom = ttk.Frame(self.left_frame, style="TFrame")
        self.button_frame_bottom.pack(side=tk.BOTTOM, anchor=tk.SW, padx=10, pady=10)

        ttk.Button(self.button_frame_bottom, text="Minimize", command=self.minimize_window, style="Blue.TButton").pack(side=tk.LEFT, padx=5)
        ttk.Button(self.button_frame_bottom, text="Close", command=self.exit_application, style="Blue.TButton").pack(side=tk.LEFT, padx=5)
        style.configure("Blue.TButton", foreground=self.button_color)

        self.log_frame = ttk.LabelFrame(self.right_frame, text="")
        self.log_frame.pack(pady=10, padx=10, fill=tk.BOTH, expand=True)

        self.log_text = tk.Text(self.log_frame, height=40, width=100, wrap=tk.WORD, bg=self.bg_color, fg=self.fg_color, insertbackground=self.accent_color)
        self.log_text.pack(fill=tk.BOTH, expand=True)

        self.log_handler = TextHandler(self.log_text)
        logger.addHandler(self.log_handler)

        self.thread = None

    def load_seed_file(self):
        file_path = filedialog.askopenfilename(filetypes=[("Text files", "*.txt")])
        if file_path:
            try:
                with open(file_path, 'r') as f:
                    lines = f.readlines()
                self.seed_phrases = [line.strip() for line in lines if line.strip()]
                if not self.seed_phrases:
                    raise ValueError("No valid seed phrases found in file")
                messagebox.showinfo("File Loaded", f"Loaded {len(self.seed_phrases)} seed phrases from {file_path}")
                self.start_button.config(state='normal')
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load file: {e}")
                logger.error(f"File load error: {e}")

    def validate_inputs(self):
        self.known_words.clear()
        self.options.clear()
        self.target_address = self.target_address

        for i, entry in enumerate(self.entries):
            text = entry.get().strip()
            if text:
                if ',' in text:
                    words = [w.strip() for w in text.split(',')]
                    if len(words) > 4:  # Allow up to 4 options
                        messagebox.showwarning("Warning", f"Position {i} has {len(words)} options, limiting to first 4")
                        words = words[:4]
                    self.options[i] = words
                else:
                    self.known_words[i] = text

        try:
            if self.known_words or self.options:
                validate_words(self.known_words, "known_words")
                validate_words(self.options, "options")
            logger.info(f"Target address set to: {self.target_address}")
            messagebox.showinfo("Success", "Inputs validated successfully!")
            self.start_button.config(state='normal')
        except ValueError as e:
            messagebox.showerror("Error", f"Validation failed: {e}")
            logger.error(f"Input validation error: {e}")

    def update_progress(self, current, total, valid_count, invalid_count):
     if not self.running or self.stopped or current % 1000 != 0:  # Update every 1000
        return

     def update_gui():
        percentage = (current / total) * 100 if total > 0 else 0
        self.progress['value'] = percentage
        self.status_label.config(text=f"Status: {'Paused' if self.paused else 'Processing'} ({current}/{total})")
        self.valid_count_label.config(text=f"Valid Phrases: {valid_count}")
        self.invalid_count_label.config(text=f"Invalid Phrases: {invalid_count}")

        if self.start_time:
            elapsed = time.time() - self.start_time
            h, m, s = [int(elapsed // 3600), int((elapsed % 3600) // 60), int(elapsed % 60)]
            self.time_elapsed_label.config(text=f"Elapsed: {h:02d}:{m:02d}:{s:02d}")

            if current > 0:
                rate = elapsed / current
                remaining = (total - current) * rate
                h, m, s = [int(remaining // 3600), int((remaining % 3600) // 60), int(remaining % 60)]
                self.time_remaining_label.config(text=f"Time Remaining: {h:02d}:{m:02d}:{s:02d}")
                est_completion = datetime.now() + timedelta(seconds=remaining)
                self.time_est_label.config(text=f"Est. Completion: {est_completion.strftime('%Y-%m-%d %H:%M:%S')}")
            else:
                self.time_remaining_label.config(text="Time Remaining: Calculating...")
                self.time_est_label.config(text="Est. Completion: Calculating...")

        self.root.update_idletasks()

     # Schedule the GUI update in the main thread
     self.root.after(0, update_gui)

    def start_processing(self):
        if not self.running:
            self.running = True
            self.paused = False
            self.stopped = False
            self.start_button.config(state='disabled')
            self.pause_button.config(state='normal')
            self.stop_button.config(state='normal')
            self.thread = threading.Thread(target=self.recover_seed)
            self.thread.start()

    def toggle_pause(self):
        self.paused = not self.paused
        self.pause_button.config(text="Resume" if self.paused else "Pause")

    def stop_processing(self):
        self.stopped = True
        self.running = False
        self.paused = False
        self.start_button.config(state='normal')
        self.pause_button.config(state='disabled', text="Pause")
        self.stop_button.config(state='disabled')

    def recover_seed(self):
        self.start_time = time.time()
        output_dir = "processed_results"
        os.makedirs(output_dir, exist_ok=True)
        valid_file = os.path.join(output_dir, f"valid_phrases_{timestamp}.txt")
        invalid_file = os.path.join(output_dir, f"invalid_phrases_{timestamp}.txt")

        mnemo = Mnemonic("english")
        found = False
        valid_count = 0
        invalid_count = 0
        last_mnemonic = None

        with open(valid_file, 'w') as vf, open(invalid_file, 'w') as ivf:
            vf.write(f"================ TARGET ADDRESS: {self.target_address.upper()} ================\n\n")
            vf.write(f"Processing started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            ivf.write(f"Processing started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            ivf.write(f"Target address: {self.target_address}\n\n")

            if self.seed_phrases:
                logger.info(f"Processing {len(self.seed_phrases)} seed phrases from file")
                total_items = len(self.seed_phrases)

                for idx, mnemonic in enumerate(self.seed_phrases):
                    if self.stopped or found:
                        break
                    while self.paused:
                        time.sleep(0.1)
                        if self.stopped:
                            break

                    is_valid = mnemo.check(mnemonic)
                    eth_address = None

                    if is_valid:
                        valid_count += 1
                        eth_address = get_eth_address(mnemonic)
                        result = f"Mnemonic: {mnemonic}\nAddress: {eth_address}\n\n"
                        vf.write(result)
                        if idx % 10000 == 0:  # Log every 10,000
                            logger.info(f"Valid mnemonic found: {mnemonic}")
                            logger.info(f"Generated address: {eth_address}")
                        if eth_address.lower() == self.target_address.lower():
                            found = True
                            last_mnemonic = mnemonic
                            logger.info("Target address match found!")
                            vf.write("=== MATCH FOUND! ===\n")
                            self.running = False
                            self.stop_processing()
                            break
                    else:
                        invalid_count += 1
                        eth_address = "N/A (Invalid mnemonic)"
                        result = f"Mnemonic: {mnemonic}\nAddress: {eth_address}\n\n"
                        ivf.write(result)
                        if idx % 10000 == 0:  # Log every 10,000
                            logger.debug(f"Invalid mnemonic: {mnemonic}")

                    self.update_progress(idx + 1, total_items, valid_count, invalid_count)

            else:
                logger.info("Starting seed recovery process with manual inputs")
                logger.info(f"Known words: {self.known_words}")
                logger.info(f"Options count: {dict((k, len(v)) for k, v in self.options.items())}")

                wordlist_dict = {word: idx for idx, word in enumerate(WORDLIST)}
                fixed_words = {pos: (pos, wordlist_dict[word]) for pos, word in self.known_words.items()}
                
                variable_positions = [i for i in range(12) if i not in self.known_words]
                variable_options = [self.options.get(i, WORDLIST[:3]) for i in variable_positions]  # Default to 3 options
                total_combinations = np.prod([len(opts) for opts in variable_options])
                logger.info(f"Total combinations to process (increased by ~60%): {total_combinations}")
                
                wordlist_indices = [np.array([wordlist_dict[word] for word in opts], dtype=np.int32) for opts in variable_options]
                max_len = max(len(sub) for sub in wordlist_indices) if wordlist_indices else 1
                padded_indices = [np.pad(sub, (0, max_len - len(sub)), mode='constant', constant_values=-1) for sub in wordlist_indices]
                wordlist_indices = np.array(padded_indices, dtype=np.int32)
                
                combos = list(itertools.product(*[range(len(opts)) for opts in variable_options]))
                valid_mnemonics = process_batches(combos, wordlist_indices, fixed_words)
                
                for idx in range(len(combos)):
                    if self.stopped or found:
                        break
                    while self.paused:
                        time.sleep(0.1)
                        if self.stopped:
                            break
                    
                    phrase = [""] * 12
                    for pos, word in self.known_words.items():
                        phrase[pos] = word
                    combo = combos[idx]
                    for var_idx, pos in enumerate(variable_positions):
                        phrase[pos] = variable_options[var_idx][combo[var_idx]]
                    mnemonic = " ".join(phrase)
                    
                    is_valid = mnemo.check(mnemonic) and valid_mnemonics[idx] == 1
                    eth_address = None
                    
                    if is_valid:
                        valid_count += 1
                        eth_address = get_eth_address(mnemonic)
                        result = f"Mnemonic: {mnemonic}\nAddress: {eth_address}\n\n"
                        vf.write(result)
                        if idx % 10000 == 0:  # Log every 10,000
                            logger.info(f"Valid mnemonic found: {mnemonic}")
                            logger.info(f"Generated address: {eth_address}")
                        if eth_address.lower() == self.target_address.lower():
                            found = True
                            last_mnemonic = mnemonic
                            logger.info("Target address match found!")
                            vf.write("=== MATCH FOUND! ===\n")
                            self.running = False
                            self.stop_processing()
                            break
                    else:
                        invalid_count += 1
                        eth_address = "N/A (Invalid mnemonic)"
                        result = f"Mnemonic: {mnemonic}\nAddress: {eth_address}\n\n"
                        ivf.write(result)
                        if idx % 10000 == 0:  # Log every 10,000
                            logger.debug(f"Invalid mnemonic: {mnemonic}")
                    
                    self.update_progress(idx + 1, total_combinations, valid_count, invalid_count)

        execution_time = time.time() - self.start_time
        with open(valid_file, 'a') as vf, open(invalid_file, 'a') as ivf:
            vf.write(f"Total valid mnemonics: {valid_count}\n")
            vf.write(f"Total execution time: {execution_time:.2f} seconds\n")
            vf.write(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            ivf.write(f"Total invalid mnemonics: {invalid_count}\n")
            ivf.write(f"Total execution time: {execution_time:.2f} seconds\n")
            ivf.write(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        if found:
            logger.info(f"Success! Valid results saved to: {valid_file}")
        else:
            logger.info(f"No match found. Valid results: {valid_file}, Invalid results: {invalid_file}")
        logger.info(f"Total execution time: {execution_time:.2f} seconds")
        
        self.running = False
        self.start_button.config(state='normal')
        self.pause_button.config(state='disabled')
        self.stop_button.config(state='disabled')
        self.status_label.config(text="Status: Completed" if not self.stopped else "Status: Stopped")
        self.time_remaining_label.config(text="Time Remaining: N/A")
        self.time_est_label.config(text="Est. Completion: N/A")
        
        if found:
            messagebox.showinfo("Success", f"Match found!\nMnemonic: {last_mnemonic}\nCheck: {valid_file}")
        else:
            messagebox.showinfo("Complete", "No match found. Check output files.")

    def minimize_window(self):
        self.root.iconify()

    def exit_application(self):
        if messagebox.askyesno("Exit", "Are you sure you want to exit?"):
            self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = SeedRecoveryUI(root)
    try:
        root.mainloop()
    except Exception as e:
        logger.error(f"An error occurred: {str(e)}", exc_info=True)