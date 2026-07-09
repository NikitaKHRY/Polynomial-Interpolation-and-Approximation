import tkinter as tk
from tkinter import ttk, messagebox
import os
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

def format_poly(coeffs):
    terms = []
    degree = len(coeffs) - 1
    for i, c in enumerate(coeffs):
        power = degree - i
        if abs(c) < 1e-8:
            continue
        coef_str = f"{c:.4g}"
        if power == 0:
            terms.append(f"{coef_str}")
        elif power == 1:
            terms.append(f"{coef_str}*x")
        else:
            terms.append(f"{coef_str}*x**{power}")
    return " + ".join(terms) or "0"

def compute_interpolation(xs, ys):
    # Interpolation polynomial of degree n-1
    deg = len(xs) - 1
    coeffs = np.polyfit(xs, ys, deg)
    return deg, coeffs

def compute_approximations(xs, ys):
    # Approximation polynomials for degrees 1 to interp_degree-1
    interp_deg = len(xs) - 1
    results = []  # list of (deg, coeffs, sum_sq)
    for deg in range(1, interp_deg):
        coeffs = np.polyfit(xs, ys, deg)
        y_fit = np.polyval(coeffs, xs)
        sum_sq = float(np.sum((y_fit - ys) ** 2))
        results.append((deg, coeffs, sum_sq))
    return results

def plot_curves(xs, ys, interp, approxs, canvas, text_widget, show_vars):
    # Display text: interpolation first, then approximations
    text_widget.config(state='normal')
    text_widget.delete('1.0', tk.END)
    deg_i, coeffs_i = interp
    text_widget.insert(tk.END, f"Інтерполяція P(x) [deg={deg_i}]: {format_poly(coeffs_i)}\n")
    if approxs:
        text_widget.insert(tk.END, "\nАпроксимація:\n")
        for deg, coeffs, sum_sq in approxs:
            text_widget.insert(tk.END, f" Степень полінома {deg}: {format_poly(coeffs)}  |  Похибка={sum_sq:.4g}\n")
    text_widget.config(state='disabled')

    # Plot
    fig = Figure(figsize=(6,4), dpi=100)
    ax = fig.add_subplot(111)
    x_plot = np.linspace(min(xs), max(xs), 400)
    # Scatter data
    ax.scatter(xs, ys, color='black', marker='o', label='Data')
    # Interpolation always shown
    y_interp = np.polyval(coeffs_i, x_plot)
    ax.plot(x_plot, y_interp, label=f'Interp deg={deg_i}')
    # Approx curves if selected
    for deg, coeffs, _ in approxs:
        if show_vars.get(deg, tk.BooleanVar()).get():
            y_plot = np.polyval(coeffs, x_plot)
            ax.plot(x_plot, y_plot, label=f'Approx deg={deg}')
    ax.legend()

    # Render
    for w in canvas.winfo_children(): w.destroy()
    canvas_fig = FigureCanvasTkAgg(fig, master=canvas)
    canvas_fig.draw()
    canvas_fig.get_tk_widget().pack(fill=tk.BOTH, expand=True)

class InterpolatorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Polynomial Interpolation & Approximation")
        self.geometry("1000x800")

        # Controls
        ctrl_frame = ttk.Frame(self)
        ctrl_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)
        ttk.Label(ctrl_frame, text="Number of points:").pack(side=tk.LEFT)
        self.num_var = tk.IntVar(value=5)
        self.num_spin = ttk.Spinbox(ctrl_frame, from_=2, to=10,
                                    textvariable=self.num_var,
                                    width=5,
                                    command=self.build_point_entries)
        self.num_spin.pack(side=tk.LEFT, padx=5)
        load_btn = ttk.Button(ctrl_frame, text="Load datafile.txt", command=self.load_from_file)
        load_btn.pack(side=tk.LEFT, padx=5)
        compute_btn = ttk.Button(ctrl_frame, text="Compute & Plot", command=self.compute)
        compute_btn.pack(side=tk.LEFT, padx=5)

        # Entry grid
        self.points_frame = ttk.Frame(self)
        self.points_frame.pack(side=tk.TOP, fill=tk.X, padx=10)
        self.build_point_entries()

        # Toggle checkbuttons for approximations
        self.toggle_frame = ttk.Frame(self)
        self.toggle_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)
        ttk.Label(self.toggle_frame, text="Show approximations:").pack(anchor=tk.W)
        self.show_vars = {}

        # Polynomial display
        self.text_frame = ttk.Frame(self)
        self.text_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)
        ttk.Label(self.text_frame, text="Functions:").pack(anchor=tk.W)
        self.poly_text = tk.Text(self.text_frame, height=10, state='disabled')
        self.poly_text.pack(fill=tk.X)

        # Plot area
        self.plot_frame = ttk.Frame(self)
        self.plot_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=10)

    def build_point_entries(self):
        for w in self.points_frame.winfo_children(): w.destroy()
        self.entries = []
        n = self.num_var.get()
        ttk.Label(self.points_frame, text="Enter points (x, y):").grid(row=0, column=0, columnspan=2)
        for i in range(n):
            ttk.Label(self.points_frame, text=f"Point {i+1}:").grid(row=i+1, column=0, sticky=tk.E)
            x_e = ttk.Entry(self.points_frame, width=10)
            y_e = ttk.Entry(self.points_frame, width=10)
            x_e.grid(row=i+1, column=1)
            y_e.grid(row=i+1, column=2)
            self.entries.append((x_e, y_e))

    def load_from_file(self):
        path = os.path.join(os.path.dirname(__file__), "datafile.txt")
        if not os.path.isfile(path):
            messagebox.showerror("Error", f"File not found: {path}")
            return
        try:
            with open(path) as f:
                lines = [ln.strip() for ln in f if ln.strip()]
            pts = []
            for i, ln in enumerate(lines, 1):
                parts = ln.split()
                if len(parts) != 2:
                    raise ValueError(f"Line {i}: expected 2 values, got {len(parts)}")
                x, y = float(parts[0]), float(parts[1])
                pts.append((x, y))
            if len(pts) < 2:
                raise ValueError("At least two points required")
            self.num_var.set(len(pts)); self.build_point_entries()
            for (xe, ye), (x, y) in zip(self.entries, pts):
                xe.delete(0, tk.END); xe.insert(0, str(x))
                ye.delete(0, tk.END); ye.insert(0, str(y))
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def compute(self):
        try:
            xs, ys = [], []
            for idx, (xe, ye) in enumerate(self.entries, 1):
                xv, yv = xe.get().strip(), ye.get().strip()
                if not xv or not yv:
                    raise ValueError(f"Point {idx}: missing value")
                xv, yv = float(xv), float(yv)
                xs.append(xv); ys.append(yv)
            if len(set(xs)) != len(xs):
                raise ValueError("Duplicate x-values not allowed")
            # Compute interpolation and approximations
            interp = compute_interpolation(xs, ys)
            approxs = compute_approximations(xs, ys)
            # Setup toggles
            for widget in self.toggle_frame.winfo_children()[1:]: widget.destroy()
            self.show_vars.clear()
            for deg, _, _ in approxs:
                var = tk.BooleanVar(value=True)
                cb = ttk.Checkbutton(self.toggle_frame, text=f"deg={deg}", variable=var,
                                     command=lambda: plot_curves(xs, ys, interp, approxs,
                                                                 self.plot_frame, self.poly_text,
                                                                 self.show_vars))
                cb.pack(side=tk.LEFT)
                self.show_vars[deg] = var
            # Initial plot and text
            plot_curves(xs, ys, interp, approxs, self.plot_frame, self.poly_text, self.show_vars)
        except Exception as e:
            messagebox.showerror("Invalid input", str(e))

if __name__ == '__main__':
    app = InterpolatorApp()
    app.mainloop()
