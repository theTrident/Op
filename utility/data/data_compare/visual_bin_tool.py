import os
from datetime import datetime
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from AGOPS.lib import bf16skl


class BinaryFileComparator:

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Binary File Comparison Tool")
        self.root.geometry("1000x700")
        self.root.configure(bg="#f0f0f0")

        # File paths
        self.file1_path = ""
        self.file2_path = ""

        # Add analysis related variables
        self.data1 = None
        self.data2 = None
        self.diff_data = None
        self.analysis_results = None

        self.cosine_threshold_var = tk.StringVar(value="0.9")
        self.mse_threshold_var = tk.StringVar(value="100")
        self.auto_analysis_results = None

        # Variables
        self.data_type_var = tk.StringVar(value="bf16")
        self.tolerance_var = tk.StringVar(value="1e-6")
        self.shape_var = tk.StringVar(value="")
        self.slice_var = tk.StringVar(value="")
        self.show_diff_var = tk.StringVar(value="16")

        self.setup_ui()

    def setup_ui(self):
        """Setup the user interface"""
        # Title
        title_label = tk.Label(self.root, text="Binary File Comparison Tool", font=("Arial", 16, "bold"), bg="#f0f0f0", fg="#2c3e50")
        title_label.pack(pady=10)

        # File selection
        self.create_file_selection()

        # Parameter configuration
        self.create_parameter_config()

        # Control buttons
        self.create_control_buttons()

        # Results area
        self.create_results_area()

        # Status bar
        self.create_status_bar()

    def create_file_selection(self):
        """Create file selection section"""
        file_frame = tk.LabelFrame(self.root, text="File Selection", font=("Arial", 12, "bold"), bg="#f0f0f0", fg="#2c3e50", padx=10, pady=10)
        file_frame.pack(fill=tk.X, padx=10, pady=5)

        # File 1
        file1_frame = tk.Frame(file_frame, bg="#f0f0f0")
        file1_frame.pack(fill=tk.X, pady=2)

        tk.Label(file1_frame, text="File 1 (SIMU):", font=("Arial", 10), bg="#f0f0f0", width=12, anchor="w").pack(side=tk.LEFT)

        self.file1_entry = tk.Entry(file1_frame, font=("Arial", 10), width=60)
        self.file1_entry.pack(side=tk.LEFT, padx=(0, 5), fill=tk.X, expand=True)

        tk.Button(file1_frame, text="Browse", command=self.browse_file1, bg="#3498db", fg="white", font=("Arial", 9)).pack(side=tk.RIGHT)

        # File 2
        file2_frame = tk.Frame(file_frame, bg="#f0f0f0")
        file2_frame.pack(fill=tk.X, pady=2)

        tk.Label(file2_frame, text="File 2 (ENGI):", font=("Arial", 10), bg="#f0f0f0", width=12, anchor="w").pack(side=tk.LEFT)

        self.file2_entry = tk.Entry(file2_frame, font=("Arial", 10), width=60)
        self.file2_entry.pack(side=tk.LEFT, padx=(0, 5), fill=tk.X, expand=True)

        tk.Button(file2_frame, text="Browse", command=self.browse_file2, bg="#3498db", fg="white", font=("Arial", 9)).pack(side=tk.RIGHT)

        # File info
        self.file_info_label = tk.Label(file_frame, text="Please select files to compare", font=("Arial", 10), bg="#f0f0f0", fg="#7f8c8d")
        self.file_info_label.pack(pady=5)

    def create_parameter_config(self):
        """Create parameter configuration section"""
        param_frame = tk.LabelFrame(self.root,
                                    text="Parameter Configuration",
                                    font=("Arial", 12, "bold"),
                                    bg="#f0f0f0",
                                    fg="#2c3e50",
                                    padx=10,
                                    pady=10)
        param_frame.pack(fill=tk.X, padx=10, pady=5)

        # First row
        row1 = tk.Frame(param_frame, bg="#f0f0f0")
        row1.pack(fill=tk.X, pady=2)

        # Data Type
        tk.Label(row1, text="Data Type:", font=("Arial", 10), bg="#f0f0f0", width=12, anchor="w").pack(side=tk.LEFT)
        data_type_combo = ttk.Combobox(row1,
                                       textvariable=self.data_type_var,
                                       width=15,
                                       values=["bf16", "fp16", "float32", "int32", "int16", "int8", "uint8", "uint16", "uint32"])
        data_type_combo.pack(side=tk.LEFT, padx=(0, 20))

        # Tolerance
        tk.Label(row1, text="Tolerance:", font=("Arial", 10), bg="#f0f0f0", width=10, anchor="w").pack(side=tk.LEFT)
        tk.Entry(row1, textvariable=self.tolerance_var, font=("Arial", 10), width=15).pack(side=tk.LEFT)

        # Second row
        row2 = tk.Frame(param_frame, bg="#f0f0f0")
        row2.pack(fill=tk.X, pady=2)

        # Shape
        tk.Label(row2, text="Shape:", font=("Arial", 10), bg="#f0f0f0", width=12, anchor="w").pack(side=tk.LEFT)
        self.shape_entry = tk.Entry(row2, textvariable=self.shape_var, font=("Arial", 10), width=20)
        self.shape_entry.pack(side=tk.LEFT, padx=(0, 20))

        # Add placeholder text functionality
        self.add_placeholder(self.shape_entry, "e.g., 1,32,16,16")

        # Show differences
        tk.Label(row2, text="Show Values:", font=("Arial", 10), bg="#f0f0f0", width=12, anchor="w").pack(side=tk.LEFT)
        tk.Entry(row2, textvariable=self.show_diff_var, font=("Arial", 10), width=10).pack(side=tk.LEFT)

        # Third row
        row3 = tk.Frame(param_frame, bg="#f0f0f0")
        row3.pack(fill=tk.X, pady=2)

        # Fourth row
        row4 = tk.Frame(param_frame, bg="#f0f0f0")
        row4.pack(fill=tk.X, pady=2)

        # Cosine threshold
        tk.Label(row4, text="Cos Threshold:", font=("Arial", 10), bg="#f0f0f0", width=12, anchor="w").pack(side=tk.LEFT)
        tk.Entry(row4, textvariable=self.cosine_threshold_var, font=("Arial", 10), width=10).pack(side=tk.LEFT, padx=(0, 20))

        # MSE threshold
        tk.Label(row4, text="MSE Threshold:", font=("Arial", 10), bg="#f0f0f0", width=12, anchor="w").pack(side=tk.LEFT)
        tk.Entry(row4, textvariable=self.mse_threshold_var, font=("Arial", 10), width=10).pack(side=tk.LEFT)

        # Axis Slice
        tk.Label(row3, text="Axis Slice:", font=("Arial", 10), bg="#f0f0f0", width=12, anchor="w").pack(side=tk.LEFT)
        self.slice_entry = tk.Entry(row3, textvariable=self.slice_var, font=("Arial", 10), width=20)
        self.slice_entry.pack(side=tk.LEFT)

        # Add placeholder text functionality
        self.add_placeholder(self.slice_entry, "e.g., [0,:,0:8,0:8]")

    def add_placeholder(self, entry, placeholder_text):
        """Add placeholder text functionality to Entry widget"""
        entry.placeholder_text = placeholder_text
        entry.placeholder_color = '#999999'
        entry.default_fg_color = entry['fg']

        def on_focusin(event):
            if entry.get() == entry.placeholder_text:
                entry.delete(0, tk.END)
                entry.config(fg=entry.default_fg_color)

        def on_focusout(event):
            if entry.get() == '':
                entry.insert(0, entry.placeholder_text)
                entry.config(fg=entry.placeholder_color)

        # Set initial placeholder
        entry.insert(0, placeholder_text)
        entry.config(fg=entry.placeholder_color)

        # Bind events
        entry.bind('<FocusIn>', on_focusin)
        entry.bind('<FocusOut>', on_focusout)

    def create_control_buttons(self):
        """Create control buttons"""
        control_frame = tk.Frame(self.root, bg="#f0f0f0")
        control_frame.pack(fill=tk.X, pady=10)

        # Compare button
        tk.Button(control_frame,
                  text="Compare Files",
                  command=self.compare_files,
                  bg="#2ecc71",
                  fg="white",
                  font=("Arial", 12, "bold"),
                  height=2,
                  width=15).pack(side=tk.LEFT, padx=(10, 10))

        # New: Dimension analysis button
        tk.Button(control_frame,
                  text="Analyze Dimensions",
                  command=self.analyze_dimensions,
                  bg="#e74c3c",
                  fg="white",
                  font=("Arial", 10, "bold"),
                  height=2,
                  width=18).pack(side=tk.LEFT, padx=(0, 10))

        # Clear button
        tk.Button(control_frame, text="Clear Results", command=self.clear_results, bg="#95a5a6", fg="white", font=("Arial", 10), height=2,
                  width=12).pack(side=tk.LEFT, padx=(0, 10))

        # Auto dimension analysis button
        tk.Button(control_frame,
                  text="Auto Analysis",
                  command=self.auto_dimension_analysis,
                  bg="#9b59b6",
                  fg="white",
                  font=("Arial", 10, "bold"),
                  height=2,
                  width=15).pack(side=tk.LEFT, padx=(0, 10))

        # Save button
        tk.Button(control_frame, text="Save Results", command=self.save_results, bg="#3498db", fg="white", font=("Arial", 10), height=2,
                  width=12).pack(side=tk.LEFT, padx=(0, 10))

    def create_results_area(self):
        """Create results display area"""
        results_frame = tk.LabelFrame(self.root, text="Comparison Results", font=("Arial", 12, "bold"), bg="#f0f0f0", fg="#2c3e50", padx=10, pady=10)
        results_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # Text widget with scrollbar
        text_frame = tk.Frame(results_frame, bg="#f0f0f0")
        text_frame.pack(fill=tk.BOTH, expand=True)

        self.result_text = tk.Text(text_frame, font=("Consolas", 10), bg="#2c3e50", fg="#ecf0f1", wrap=tk.WORD, padx=10, pady=10)

        scrollbar = tk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.result_text.yview)
        self.result_text.configure(yscrollcommand=scrollbar.set)

        self.result_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    def create_status_bar(self):
        """Create status bar"""
        self.status_label = tk.Label(self.root,
                                     text="Ready to compare files",
                                     font=("Arial", 10),
                                     bg="#ecf0f1",
                                     fg="#2c3e50",
                                     relief=tk.SUNKEN,
                                     anchor="w",
                                     padx=10)
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X)

    def browse_file1(self):
        """Browse for first file"""
        filename = filedialog.askopenfilename(title="Select First Binary File (SIMU)", filetypes=[("Binary files", "*.bin"), ("All files", "*.*")])
        if filename:
            self.file1_path = filename
            self.file1_entry.delete(0, tk.END)
            self.file1_entry.insert(0, filename)
            self.update_file_info()

    def browse_file2(self):
        """Browse for second file"""
        filename = filedialog.askopenfilename(title="Select Second Binary File (ENGI)", filetypes=[("Binary files", "*.bin"), ("All files", "*.*")])
        if filename:
            self.file2_path = filename
            self.file2_entry.delete(0, tk.END)
            self.file2_entry.insert(0, filename)
            self.update_file_info()

    def update_file_info(self):
        """Update file information display"""
        if self.file1_path and self.file2_path:
            try:
                size1 = os.path.getsize(self.file1_path)
                size2 = os.path.getsize(self.file2_path)

                size_info = f"File1: {size1:,} bytes | File2: {size2:,} bytes"
                if size1 == size2:
                    size_info += " | Same size"
                    self.file_info_label.config(text=size_info, fg="#27ae60")
                else:
                    size_info += " | Different sizes"
                    self.file_info_label.config(text=size_info, fg="#e74c3c")

            except Exception as e:
                self.file_info_label.config(text=f"Error reading file info: {str(e)}", fg="#e74c3c")
        elif self.file1_path:
            size1 = os.path.getsize(self.file1_path)
            self.file_info_label.config(text=f"File1: {size1:,} bytes | Please select second file", fg="#f39c12")
        elif self.file2_path:
            size2 = os.path.getsize(self.file2_path)
            self.file_info_label.config(text=f"File2: {size2:,} bytes | Please select first file", fg="#f39c12")

    def get_shape_value(self):
        """Get shape value, ignoring placeholder text"""
        shape_text = self.shape_var.get()
        if shape_text == "e.g., 1,32,16,16" or not shape_text.strip():
            return ""
        return shape_text

    def get_slice_value(self):
        """Get slice value, ignoring placeholder text"""
        slice_text = self.slice_var.get()
        if slice_text == "e.g., [0,:,0:8,0:8]" or not slice_text.strip():
            return ""
        return slice_text

    def parse_shape(self, shape_str):
        """Parse shape string"""
        if not shape_str.strip():
            return None
        try:
            parts = [int(x.strip()) for x in shape_str.split(',')]
            return tuple(parts)
        except ValueError:
            raise ValueError(f"Invalid shape format: {shape_str}")

    def parse_slice(self, slice_str):
        """Parse slice string"""
        if not slice_str.strip():
            return None
        try:
            # Simple parsing for basic slice notation
            slice_str = slice_str.strip().strip('[]')
            if not slice_str:
                return None
            return eval(f"np.s_[{slice_str}]")
        except:
            raise ValueError(f"Invalid slice format: {slice_str}")

    def read_binary_file(self, filepath, data_type, shape=None):
        """Read binary file and return numpy array"""
        try:
            # Map data types
            dtype_map = {
                'float32': np.float32,
                'float64': np.float64,
                'int32': np.int32,
                'int16': np.int16,
                'int8': np.int8,
                'uint8': np.uint8,
                'uint16': np.uint16,
                'uint32': np.uint32,
                'fp16': np.float16,
                'bf16': np.uint16,
            }

            dtype = dtype_map.get(data_type, np.float32)

            # Read binary data
            if data_type == 'bf16':
                bin_data = bf16skl.bf16tofp32(np.fromfile(filepath, dtype=np.int16))
                data = np.array(bin_data).reshape(shape)
            else:
                data = np.fromfile(filepath, dtype=dtype)

            # Reshape if shape is provided
            if shape:
                data = data.reshape(shape)

            return data

        except Exception as e:
            raise Exception(f"Error reading {filepath}: {str(e)}")

    def calculate_metrics(self, data1, data2):
        """Calculate cosine similarity and MSE"""
        # Flatten arrays for calculation
        flat1 = data1.flatten()
        flat2 = data2.flatten()

        # Cosine similarity
        dot_product = np.dot(flat1, flat2)
        norm1 = np.linalg.norm(flat1)
        norm2 = np.linalg.norm(flat2)

        if norm1 == 0 or norm2 == 0:
            cosine_sim = 0.0
        else:
            cosine_sim = dot_product / (norm1 * norm2)

        # Mean Squared Error
        mse = np.mean((flat1 - flat2)**2)

        return cosine_sim, mse

    def format_array_values(self, arr, max_values=16):
        """Format array values for display"""
        flat = arr.flatten()
        if len(flat) <= max_values:
            values = flat
        else:
            values = flat[:max_values]

        # Format values with appropriate precision
        if arr.dtype in [np.float32, np.float64]:
            formatted = [f"{val:.1f}" if abs(val) >= 1 else f"{val:.6f}" for val in values]
        else:
            formatted = [f"{val}" for val in values]

        result = "[" + ", ".join(formatted)
        if len(flat) > max_values:
            result += ", ..."
        result += "]"

        return result

    def compare_files(self):
        """Compare the selected files"""
        try:
            if not self.file1_path or not self.file2_path:
                messagebox.showerror("Error", "Please select both files first")
                return

            self.status_label.config(text="Comparing files...", fg="#e67e22")
            self.root.update()

            # Get parameters
            data_type = self.data_type_var.get()
            tolerance = float(self.tolerance_var.get())
            shape_str = self.get_shape_value()
            slice_str = self.get_slice_value()
            show_values = int(self.show_diff_var.get())

            # Parse shape and slice
            shape = self.parse_shape(shape_str) if shape_str.strip() else None
            axis_slice = self.parse_slice(slice_str) if slice_str.strip() else None

            # Read files
            data1 = self.read_binary_file(self.file1_path, data_type, shape)
            data2 = self.read_binary_file(self.file2_path, data_type, shape)

            # Add after reading data (approximately in the middle of compare_files method)
            # Store data for subsequent analysis
            self.data1 = data1
            self.data2 = data2
            self.diff_data = data2 - data1  # Calculate differences

            # Apply slice if specified
            if axis_slice:
                data1 = data1[axis_slice]
                data2 = data2[axis_slice]

            # Calculate metrics
            cosine_sim, mse = self.calculate_metrics(data1, data2)

            # Format results
            result_text = ""

            # Data values
            simu_values = self.format_array_values(data1, show_values)
            engi_values = self.format_array_values(data2, show_values)

            result_text += f"[DATA][SIMU]: {simu_values}\n"
            result_text += f"[DATA][ENGI]: {engi_values}\n"

            # Shape information
            result_text += f"[Shape]: SIMU- {data1.shape} ENGI- {data2.shape}\n"

            # Results
            result_text += f"[RESULT][Similarity]: [OUTPUT-NAME: output] "
            result_text += f"[Cosine Similarity: {cosine_sim:.16f} "
            result_text += f"Mean Squared Error: {mse:.15f}]\n"

            # Additional statistics
            result_text += "\n" + "=" * 80 + "\n"
            result_text += "DETAILED ANALYSIS:\n"
            result_text += "=" * 80 + "\n"

            # Difference analysis
            diff = data1 - data2
            max_diff = np.max(np.abs(diff))
            mean_diff = np.mean(np.abs(diff))

            result_text += f"Maximum absolute difference: {max_diff:.10f}\n"
            result_text += f"Mean absolute difference: {mean_diff:.10f}\n"
            result_text += f"Tolerance threshold: {tolerance}\n"

            # Check if within tolerance
            within_tolerance = max_diff <= tolerance
            result_text += f"Within tolerance: {'YES' if within_tolerance else 'NO'}\n"

            # Statistics
            result_text += f"\nSIMU Statistics:\n"
            result_text += f"  Min: {np.min(data1):.6f}, Max: {np.max(data1):.6f}\n"
            result_text += f"  Mean: {np.mean(data1):.6f}, Std: {np.std(data1):.6f}\n"

            result_text += f"\nENGI Statistics:\n"
            result_text += f"  Min: {np.min(data2):.6f}, Max: {np.max(data2):.6f}\n"
            result_text += f"  Mean: {np.mean(data2):.6f}, Std: {np.std(data2):.6f}\n"

            # Display results
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, result_text)

            # Update status
            if within_tolerance:
                self.status_label.config(text="Comparison completed - Files match within tolerance", fg="#27ae60")
            else:
                self.status_label.config(text="Comparison completed - Files differ beyond tolerance", fg="#e74c3c")

        except Exception as e:
            error_msg = f"Comparison failed: {str(e)}"
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, error_msg)
            self.status_label.config(text="Comparison failed", fg="#e74c3c")
            messagebox.showerror("Error", error_msg)

    def clear_results(self):
        """Clear all results"""
        self.result_text.delete(1.0, tk.END)
        self.status_label.config(text="Results cleared", fg="#2c3e50")

    def save_results(self):
        """Save comparison results to file"""
        try:
            current_text = self.result_text.get(1.0, tk.END).strip()

            if not current_text:
                messagebox.showwarning("Warning", "No results to save")
                return

            filename = filedialog.asksaveasfilename(title="Save Comparison Results",
                                                    defaultextension=".txt",
                                                    filetypes=[("Text files", "*.txt"), ("All files", "*.*")])

            if filename:
                with open(filename, 'w', encoding='utf-8') as f:
                    f.write(f"Binary File Comparison Results\n")
                    f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    f.write("=" * 80 + "\n\n")

                    if self.file1_path:
                        f.write(f"File 1 (SIMU): {self.file1_path}\n")
                    if self.file2_path:
                        f.write(f"File 2 (ENGI): {self.file2_path}\n")
                    f.write("\n")

                    f.write(current_text)

                messagebox.showinfo("Success", f"Results saved to:\n{filename}")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to save results:\n{str(e)}")

    def analyze_dimensions(self):
        """Analyze differences across dimensions"""
        if self.data1 is None or self.data2 is None:
            messagebox.showwarning("Warning", "Please compare files first")
            return

        if self.data1.shape != self.data2.shape:
            messagebox.showerror("Error", "Data shapes do not match")
            return

        # Calculate statistical metrics for each dimension
        ndim = self.diff_data.ndim
        shape = self.diff_data.shape

        results = []

        for dim in range(ndim):
            # Calculate statistics along other dimensions
            axes = tuple(i for i in range(ndim) if i != dim)

            if axes:
                max_diff = np.max(np.abs(self.diff_data), axis=axes)
                mean_diff = np.mean(np.abs(self.diff_data), axis=axes)
                std_diff = np.std(self.diff_data, axis=axes)
            else:
                max_diff = np.abs(self.diff_data)
                mean_diff = np.abs(self.diff_data)
                std_diff = np.zeros_like(self.diff_data)

            results.append({
                'dimension': dim,
                'size': shape[dim],
                'max_diff_overall': np.max(max_diff),
                'mean_diff_overall': np.mean(mean_diff),
                'std_diff_overall': np.mean(std_diff),
                'max_diff_profile': max_diff,
                'mean_diff_profile': mean_diff,
                'std_diff_profile': std_diff
            })

        self.analysis_results = results
        self.show_dimension_analysis()

    def show_dimension_analysis(self):
        """Display dimension analysis results"""
        if not self.analysis_results:
            return

        # Create new window for analysis results
        analysis_window = tk.Toplevel(self.root)
        analysis_window.title("Dimension Analysis Results")
        analysis_window.geometry("1200x800")

        # Create notebook for multiple tabs
        notebook = ttk.Notebook(analysis_window)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Statistics table tab
        self.create_stats_tab(notebook)

        # Visualization tab
        self.create_visualization_tab(notebook)

    def create_stats_tab(self, notebook):
        """Create statistics table tab"""
        stats_frame = ttk.Frame(notebook)
        notebook.add(stats_frame, text="Statistical Results")

        # Create table
        columns = ('Dimension', 'Size', 'Max Diff', 'Mean Diff', 'Std Diff', 'Importance Score')
        tree = ttk.Treeview(stats_frame, columns=columns, show='headings', height=15)

        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=120, anchor='center')

        # Fill data
        for result in self.analysis_results:
            importance = result['max_diff_overall'] * result['mean_diff_overall']
            tree.insert('',
                        'end',
                        values=(f"Dim {result['dimension']}", result['size'], f"{result['max_diff_overall']:.6f}",
                                f"{result['mean_diff_overall']:.6f}", f"{result['std_diff_overall']:.6f}", f"{importance:.8f}"))

        tree.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Add summary information
        if self.analysis_results:
            max_diffs = [r['max_diff_overall'] for r in self.analysis_results]
            max_dim = np.argmax(max_diffs)

            summary_text = f"""
    Analysis Summary:
    - Data Shape: {self.data1.shape}
    - Overall Max Diff: {np.max(np.abs(self.diff_data)):.6f}
    - Overall Mean Diff: {np.mean(np.abs(self.diff_data)):.6f}
    - Dimension with Max Diff: Dimension {max_dim} (Max Diff: {max_diffs[max_dim]:.6f})
            """

            summary_label = tk.Label(stats_frame, text=summary_text.strip(), justify=tk.LEFT, font=('Consolas', 10), bg='#f0f0f0')
            summary_label.pack(anchor=tk.W, padx=10, pady=10)

    def create_visualization_tab(self, notebook):
        """Create visualization tab"""
        viz_frame = ttk.Frame(notebook)
        notebook.add(viz_frame, text="Visual Analysis")

        # Create scrollable frame for multiple heatmaps
        canvas_frame = tk.Canvas(viz_frame)
        scrollbar = ttk.Scrollbar(viz_frame, orient="vertical", command=canvas_frame.yview)
        scrollable_frame = ttk.Frame(canvas_frame)

        scrollable_frame.bind("<Configure>", lambda e: canvas_frame.configure(scrollregion=canvas_frame.bbox("all")))

        canvas_frame.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas_frame.configure(yscrollcommand=scrollbar.set)

        # Calculate cosine similarity for each dimension
        cosine_similarities = self.calculate_cosine_similarities()

        # Create dimension heatmaps
        self.create_dimension_heatmaps(scrollable_frame, cosine_similarities)

        # Create summary statistics
        self.create_summary_stats(scrollable_frame, cosine_similarities)

        canvas_frame.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def calculate_cosine_similarities(self):
        """Calculate cosine similarity for each dimension"""
        from sklearn.metrics.pairwise import cosine_similarity

        similarities = {}
        ndim = self.data1.ndim

        for dim in range(ndim):
            # Reshape data for cosine similarity calculation
            if ndim == 1:
                # For 1D data
                data1_reshaped = self.data1.reshape(1, -1)
                data2_reshaped = self.data2.reshape(1, -1)
            elif ndim == 2:
                # For 2D data, calculate similarity along each dimension
                if dim == 0:
                    # Row-wise similarity
                    data1_reshaped = self.data1
                    data2_reshaped = self.data2
                else:
                    # Column-wise similarity
                    data1_reshaped = self.data1.T
                    data2_reshaped = self.data2.T
            else:
                # For higher dimensions, flatten along other axes
                axes_to_keep = [dim]
                axes_to_sum = [i for i in range(ndim) if i != dim]
                data1_reshaped = np.moveaxis(self.data1, dim, 0).reshape(self.data1.shape[dim], -1)
                data2_reshaped = np.moveaxis(self.data2, dim, 0).reshape(self.data2.shape[dim], -1)

            # Calculate cosine similarity
            if data1_reshaped.size > 0 and data2_reshaped.size > 0:
                cos_sim = cosine_similarity(data1_reshaped, data2_reshaped)
                similarities[dim] = {'matrix': cos_sim, 'mean': np.mean(cos_sim), 'min': np.min(cos_sim), 'max': np.max(cos_sim)}

        return similarities

    def create_dimension_heatmaps(self, parent_frame, cosine_similarities):
        """Create heatmaps for each dimension"""
        ndim = self.diff_data.ndim

        # Create frame for heatmaps
        heatmap_frame = ttk.LabelFrame(parent_frame, text="Dimension Difference Heatmaps", padding="10")
        heatmap_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # Determine layout based on number of dimensions
        if ndim <= 3:
            cols = ndim
            rows = 1
        else:
            cols = 3
            rows = (ndim + 2) // 3

        # Create matplotlib figure
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
        if ndim == 1:
            axes = [axes]
        elif rows == 1:
            axes = axes if isinstance(axes, np.ndarray) else [axes]
        else:
            axes = axes.flatten()

        fig.suptitle('Dimension Difference Analysis', fontsize=14, fontweight='bold')

        for dim in range(ndim):
            ax = axes[dim]

            # Calculate difference slice for this dimension
            diff_slice = self.get_dimension_slice(dim)

            # Create heatmap
            if diff_slice.ndim == 2:
                im = ax.imshow(diff_slice, cmap='RdYlBu_r', aspect='auto')
                plt.colorbar(im, ax=ax, label='diff_value')
            elif diff_slice.ndim == 1:
                # For 1D data, create a vertical heatmap
                diff_2d = diff_slice.reshape(-1, 1)
                im = ax.imshow(diff_2d, cmap='RdYlBu_r', aspect='auto')
                plt.colorbar(im, ax=ax, label='diff_value')

            # Set title and labels
            ax.set_title(f'dimension {dim} diff')

            # Add cosine similarity info if available
            if dim in cosine_similarities:
                cos_sim = cosine_similarities[dim]['mean']
                ax.text(0.02,
                        0.98,
                        f'Cos Sim: {cos_sim:.4f}',
                        transform=ax.transAxes,
                        verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # Hide unused subplots
        for i in range(ndim, len(axes)):
            axes[i].set_visible(False)

        plt.tight_layout()

        # Embed into tkinter
        canvas = FigureCanvasTkAgg(fig, heatmap_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def get_dimension_slice(self, dim):
        """Get a 2D slice of difference data for visualization"""
        ndim = self.diff_data.ndim
        shape = self.diff_data.shape

        if ndim == 1:
            return self.diff_data
        elif ndim == 2:
            return self.diff_data
        elif ndim == 3:
            # For 3D data, take a slice through the middle of the other dimensions
            if dim == 0:
                mid_idx = shape[1] // 2
                return self.diff_data[:, mid_idx, :]
            elif dim == 1:
                mid_idx = shape[0] // 2
                return self.diff_data[mid_idx, :, :]
            else:  # dim == 2
                mid_idx = shape[2] // 2
                return self.diff_data[:, :, mid_idx]
        else:
            # For higher dimensions, project onto 2D
            axes_to_sum = [i for i in range(ndim) if i != dim]
            if len(axes_to_sum) >= 2:
                # Sum over all but two dimensions
                keep_axes = [dim, axes_to_sum[0]]
                sum_axes = tuple(axes_to_sum[1:])
                result = np.sum(self.diff_data, axis=sum_axes)
                # Ensure the result is 2D
                if result.ndim == 1:
                    return result.reshape(-1, 1)
                return result
            else:
                return np.sum(self.diff_data, axis=tuple(axes_to_sum))

    def create_summary_stats(self, parent_frame, cosine_similarities):
        """Create summary statistics including cosine similarities"""
        stats_frame = ttk.LabelFrame(parent_frame, text="Summary Statistics", padding="10")
        stats_frame.pack(fill=tk.X, padx=10, pady=5)

        # Create text widget for statistics
        text_widget = tk.Text(stats_frame, height=10, font=('Consolas', 10))
        text_widget.pack(fill=tk.BOTH, expand=True)

        # Calculate overall statistics
        overall_diff = np.abs(self.diff_data)
        stats_text = f"""
    DIFFERENCE ANALYSIS SUMMARY
    {'='*50}

    Data Shape: {self.data1.shape}
    Total Elements: {self.data1.size}

    Overall Difference Statistics:
    - Max Absolute Diff: {np.max(overall_diff):.6f}
    - Mean Absolute Diff: {np.mean(overall_diff):.6f}
    - Std Deviation: {np.std(self.diff_data):.6f}
    - RMS Difference: {np.sqrt(np.mean(self.diff_data**2)):.6f}

    COSINE SIMILARITY BY DIMENSION:
    {'='*50}
    """

        for dim, sim_data in cosine_similarities.items():
            stats_text += f"""
    Dimension {dim}:
    - Mean Cosine Similarity: {sim_data['mean']:.6f}
    - Min Cosine Similarity:  {sim_data['min']:.6f}
    - Max Cosine Similarity:  {sim_data['max']:.6f}
    """

        # Add dimension-wise difference statistics
        stats_text += f"\nDIMENSION-WISE DIFFERENCE STATISTICS:\n{'='*50}\n"

        for result in self.analysis_results:
            dim = result['dimension']
            stats_text += f"""
    Dimension {dim} (Size: {result['size']}):
    - Max Difference: {result['max_diff_overall']:.6f}
    - Mean Difference: {result['mean_diff_overall']:.6f}
    - Std Difference: {result['std_diff_overall']:.6f}
    """

        text_widget.insert(tk.END, stats_text)
        text_widget.config(state=tk.DISABLED)

    def analyze_dimension_recursive(self, dim, slice_obj, depth, cosine_threshold, mse_threshold):
        """Recursively analyze dimension with proper None handling"""
        # Create slice tuple for data extraction
        slice_tuple = [slice(None)] * self.data1.ndim
        slice_tuple[dim] = slice_obj
        slice_tuple = tuple(slice_tuple)

        # Extract data slices
        data1_slice = self.data1[slice_tuple]
        data2_slice = self.data2[slice_tuple]

        # Calculate metrics
        cosine, mse = self.calculate_metrics(data1_slice, data2_slice)

        # Check if thresholds are met
        passed = cosine >= cosine_threshold and mse <= mse_threshold

        result = {'slice': slice_obj, 'cosine': cosine, 'mse': mse, 'passed': passed, 'depth': depth}

        # If failed and can split further, recurse
        if not passed and self.can_split_slice(slice_obj) and depth < 10:  # Max depth limit
            left_slice, right_slice = self.split_slice(slice_obj)
            result['children'] = [
                self.analyze_dimension_recursive(dim, left_slice, depth + 1, cosine_threshold, mse_threshold),
                self.analyze_dimension_recursive(dim, right_slice, depth + 1, cosine_threshold, mse_threshold)
            ]

        return result

    def can_split_slice(self, slice_obj):
        """Check if slice can be further split"""
        if isinstance(slice_obj, slice):
            start = slice_obj.start if slice_obj.start is not None else 0
            stop = slice_obj.stop
            if stop is None:
                return False
            return stop - start > 1
        return False

    def split_slice(self, slice_obj):
        """Split slice in half"""
        if isinstance(slice_obj, slice):
            start = slice_obj.start if slice_obj.start is not None else 0
            stop = slice_obj.stop
            if stop is None:
                return slice_obj, slice_obj
            mid = (start + stop) // 2
            return slice(start, mid), slice(mid, stop)
        return slice_obj, slice_obj

    def format_slice_display(self, slice_obj):
        """Format slice for display"""
        if isinstance(slice_obj, slice):
            start = slice_obj.start if slice_obj.start is not None else 0
            stop = slice_obj.stop if slice_obj.stop is not None else "end"
            return f"[{start}:{stop}]"
        return str(slice_obj)

    def auto_dimension_analysis(self):
        """Auto dimension analysis"""
        if self.data1 is None or self.data2 is None:
            messagebox.showwarning("Warning", "Please compare files first")
            return

        if self.data1.shape != self.data2.shape:
            messagebox.showerror("Error", "Data shapes do not match")
            return

        try:
            cosine_threshold = float(self.cosine_threshold_var.get())
            mse_threshold = float(self.mse_threshold_var.get())

            # Calculate overall metrics
            overall_cosine, overall_mse = self.calculate_metrics(self.data1, self.data2)

            # Check if further analysis is needed
            need_analysis = overall_cosine < cosine_threshold or overall_mse > mse_threshold

            if not need_analysis:
                messagebox.showinfo(
                    "Analysis Result",
                    f"Overall metrics meet thresholds:\nCosine: {overall_cosine:.6f} (>= {cosine_threshold})\nMSE: {overall_mse:.6f} (<= {mse_threshold})"
                )
                return

            # Execute recursive analysis
            self.auto_analysis_results = {
                'overall': {
                    'cosine': overall_cosine,
                    'mse': overall_mse,
                    'passed': False
                },
                'dimensions': [],
                'thresholds': {
                    'cosine': cosine_threshold,
                    'mse': mse_threshold
                }
            }

            # Analyze each dimension
            for dim in range(self.data1.ndim):
                # Fix: Create proper initial slice for each dimension
                initial_slice = slice(0, self.data1.shape[dim])
                dim_results = self.analyze_dimension_recursive(dim, initial_slice, 0, cosine_threshold, mse_threshold)
                self.auto_analysis_results['dimensions'].append({'dimension': dim, 'size': self.data1.shape[dim], 'results': dim_results})

            self.show_auto_analysis_results()

        except Exception as e:
            messagebox.showerror("Error", f"Auto analysis failed: {str(e)}")

    def show_auto_analysis_results(self):
        """Display auto analysis results in a new window"""
        if not hasattr(self, 'auto_analysis_results') or not self.auto_analysis_results:
            messagebox.showwarning("Warning", "No analysis results to display")
            return

        # Create results window
        results_window = tk.Toplevel(self.root)
        results_window.title("Auto Dimension Analysis Results")
        results_window.geometry("800x600")

        # Create main frame with scrollbar
        main_frame = ttk.Frame(results_window)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Create canvas and scrollbar
        canvas = tk.Canvas(main_frame)
        scrollbar = ttk.Scrollbar(main_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)

        scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        # Pack canvas and scrollbar
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Display overall results
        overall_frame = ttk.LabelFrame(scrollable_frame, text="Overall Results", padding=10)
        overall_frame.pack(fill=tk.X, padx=5, pady=5)

        overall = self.auto_analysis_results['overall']
        thresholds = self.auto_analysis_results['thresholds']

        ttk.Label(overall_frame, text=f"Overall Cosine Similarity: {overall['cosine']:.6f} (Threshold: {thresholds['cosine']})").pack(anchor=tk.W)
        ttk.Label(overall_frame, text=f"Overall MSE: {overall['mse']:.6f} (Threshold: {thresholds['mse']})").pack(anchor=tk.W)
        ttk.Label(overall_frame, text=f"Overall Status: {'PASSED' if overall['passed'] else 'FAILED'}").pack(anchor=tk.W)

        # Display dimension results
        for dim_data in self.auto_analysis_results['dimensions']:
            dim_frame = ttk.LabelFrame(scrollable_frame, text=f"Dimension {dim_data['dimension']} (Size: {dim_data['size']})", padding=10)
            dim_frame.pack(fill=tk.X, padx=5, pady=5)

            # Create treeview for hierarchical display
            tree = ttk.Treeview(dim_frame, columns=('Slice', 'Cosine', 'MSE', 'Status'), show='tree headings', height=8)
            tree.heading('#0', text='Level')
            tree.heading('Slice', text='Slice Range')
            tree.heading('Cosine', text='Cosine Similarity')
            tree.heading('MSE', text='MSE')
            tree.heading('Status', text='Status')

            tree.column('#0', width=100)
            tree.column('Slice', width=120)
            tree.column('Cosine', width=150)
            tree.column('MSE', width=150)
            tree.column('Status', width=80)

            self.populate_analysis_tree(tree, '', dim_data['results'], 0)
            tree.pack(fill=tk.BOTH, expand=True)

        # Bind mouse wheel to canvas
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        canvas.bind_all("<MouseWheel>", _on_mousewheel)

    def populate_analysis_tree(self, tree, parent, result, level):
        """Populate treeview with analysis results recursively"""
        # Format slice display with proper None handling
        slice_display = self.format_slice_display(result['slice'])

        # Format metrics
        cosine_str = f"{result['cosine']:.6f}"
        mse_str = f"{result['mse']:.6f}"
        status_str = "PASS" if result['passed'] else "FAIL"

        # Insert item into tree
        item_id = tree.insert(parent, 'end', text=f"Level {level}", values=(slice_display, cosine_str, mse_str, status_str))

        # Add children if they exist
        if 'children' in result:
            for child in result['children']:
                self.populate_analysis_tree(tree, item_id, child, level + 1)

    def display_dimension_results(self, dim_data):
        """Display detailed results for a specific dimension"""
        detail_window = tk.Toplevel(self.root)
        detail_window.title(f"Dimension {dim_data['dimension']} Detailed Results")
        detail_window.geometry("900x700")

        # Create main frame
        main_frame = ttk.Frame(detail_window)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Dimension info
        info_frame = ttk.LabelFrame(main_frame, text="Dimension Information", padding=10)
        info_frame.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(info_frame, text=f"Dimension: {dim_data['dimension']}").pack(anchor=tk.W)
        ttk.Label(info_frame, text=f"Size: {dim_data['size']}").pack(anchor=tk.W)

        # Results tree
        tree_frame = ttk.LabelFrame(main_frame, text="Analysis Results", padding=10)
        tree_frame.pack(fill=tk.BOTH, expand=True)

        # Create treeview with scrollbars
        tree_container = ttk.Frame(tree_frame)
        tree_container.pack(fill=tk.BOTH, expand=True)

        tree = ttk.Treeview(tree_container, columns=('Slice', 'Cosine', 'MSE', 'Status', 'Range'), show='tree headings')

        # Configure headings
        tree.heading('#0', text='Analysis Level')
        tree.heading('Slice', text='Slice')
        tree.heading('Cosine', text='Cosine Similarity')
        tree.heading('MSE', text='Mean Squared Error')
        tree.heading('Status', text='Status')
        tree.heading('Range', text='Index Range')

        # Configure columns
        tree.column('#0', width=120)
        tree.column('Slice', width=100)
        tree.column('Cosine', width=140)
        tree.column('MSE', width=140)
        tree.column('Status', width=80)
        tree.column('Range', width=120)

        # Add scrollbars
        v_scrollbar = ttk.Scrollbar(tree_container, orient="vertical", command=tree.yview)
        h_scrollbar = ttk.Scrollbar(tree_container, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=v_scrollbar.set, xscrollcommand=h_scrollbar.set)

        # Pack tree and scrollbars
        tree.grid(row=0, column=0, sticky="nsew")
        v_scrollbar.grid(row=0, column=1, sticky="ns")
        h_scrollbar.grid(row=1, column=0, sticky="ew")

        tree_container.grid_rowconfigure(0, weight=1)
        tree_container.grid_columnconfigure(0, weight=1)

        # Populate tree with enhanced data
        self.populate_detailed_tree(tree, '', dim_data['results'], 0, dim_data['size'])

        # Expand all nodes
        def expand_all():
            for item in tree.get_children():
                tree.item(item, open=True)
                self.expand_tree_recursive(tree, item)

        expand_button = ttk.Button(tree_frame, text="Expand All", command=expand_all)
        expand_button.pack(pady=(10, 0))

        expand_all()  # Auto expand on open

    def populate_detailed_tree(self, tree, parent, result, level, dim_size):
        """Populate detailed tree with enhanced information"""
        # Get slice information with proper None handling
        slice_obj = result['slice']
        if isinstance(slice_obj, slice):
            start = slice_obj.start if slice_obj.start is not None else 0
            stop = slice_obj.stop if slice_obj.stop is not None else dim_size
            range_str = f"{start}-{stop-1}" if stop > start else f"{start}"
        else:
            range_str = str(slice_obj)

        slice_display = self.format_slice_display(slice_obj)

        # Format metrics with more precision
        cosine_str = f"{result['cosine']:.8f}"
        mse_str = f"{result['mse']:.8f}"
        status_str = "✓ PASS" if result['passed'] else "✗ FAIL"

        # Insert item with color coding
        item_id = tree.insert(parent, 'end', text=f"Level {level}", values=(slice_display, cosine_str, mse_str, status_str, range_str))

        # Color code based on status
        if result['passed']:
            tree.set(item_id, 'Status', '✓ PASS')
        else:
            tree.set(item_id, 'Status', '✗ FAIL')

        # Add children recursively
        if 'children' in result:
            for child in result['children']:
                self.populate_detailed_tree(tree, item_id, child, level + 1, dim_size)

    def expand_tree_recursive(self, tree, item):
        """Recursively expand tree items"""
        tree.item(item, open=True)
        for child in tree.get_children(item):
            self.expand_tree_recursive(tree, child)

    def run(self):
        """Run the application"""
        self.root.mainloop()


if __name__ == "__main__":
    app = BinaryFileComparator()
    app.run()
