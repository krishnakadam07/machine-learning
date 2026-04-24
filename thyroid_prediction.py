import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import warnings
warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════
#  ENHANCED THEME COLORS - Modern Medical Dashboard
# ══════════════════════════════════════════════════════════════
C = {
    # Base colors
    "bg":           "#0a0e14",
    "bg_secondary": "#0d1117", 
    "panel":        "#151b23",
    "card":         "#1a222d",
    "card_hover":   "#1f2937",
    
    # Borders & Lines
    "border":       "#2d3748",
    "border_light": "#3d4f5f",
    "divider":      "#2a3441",
    
    # Accent colors
    "accent":       "#3b82f6",
    "accent_light": "#60a5fa",
    "accent_dark":  "#2563eb",
    
    # Status colors
    "success":      "#10b981",
    "success_light":"#34d399",
    "danger":       "#ef4444",
    "danger_light": "#f87171",
    "warning":      "#f59e0b",
    "warning_light":"#fbbf24",
    
    # Special colors
    "purple":       "#8b5cf6",
    "purple_light": "#a78bfa",
    "cyan":         "#06b6d4",
    "pink":         "#ec4899",
    
    # Text colors
    "text":         "#f1f5f9",
    "text_secondary":"#94a3b8",
    "text_muted":   "#64748b",
    
    # Header
    "header":       "#0c1322",
    "header_accent":"#1e3a5f",
}

# Gradient-like colors for charts
CHART_PALETTE = ["#3b82f6", "#8b5cf6", "#06b6d4", "#10b981", "#f59e0b", "#ef4444", "#ec4899"]

# ══════════════════════════════════════════════════════════════
#  LOAD DATA & TRAIN MODEL
# ══════════════════════════════════════════════════════════════
try:
    df = pd.read_csv("Thyroid_Diff.csv")
except FileNotFoundError:
    # Create sample data for demonstration
    np.random.seed(42)
    n_samples = 383
    
    df = pd.DataFrame({
        'Age': np.random.randint(18, 80, n_samples),
        'Gender': np.random.choice(['F', 'M'], n_samples, p=[0.7, 0.3]),
        'Smoking': np.random.choice(['No', 'Yes'], n_samples, p=[0.8, 0.2]),
        'Hx Smoking': np.random.choice(['No', 'Yes'], n_samples, p=[0.75, 0.25]),
        'Hx Radiothreapy': np.random.choice(['No', 'Yes'], n_samples, p=[0.9, 0.1]),
        'Thyroid Function': np.random.choice(['Euthyroid', 'Clinical Hyperthyroidism', 
                                               'Clinical Hypothyroidism', 'Subclinical Hyperthyroidism',
                                               'Subclinical Hypothyroidism'], n_samples),
        'Physical Examination': np.random.choice(['Single nodular goiter-left', 'Single nodular goiter-right',
                                                   'Multinodular goiter', 'Diffuse goiter', 'Normal'], n_samples),
        'Adenopathy': np.random.choice(['No', 'Left', 'Right', 'Bilateral', 'Extensive'], n_samples, 
                                        p=[0.5, 0.15, 0.15, 0.1, 0.1]),
        'Pathology': np.random.choice(['Micropapillary', 'Papillary', 'Follicular', 'Hurthel cell'], n_samples,
                                       p=[0.3, 0.4, 0.2, 0.1]),
        'Focality': np.random.choice(['Uni-Focal', 'Multi-Focal'], n_samples, p=[0.6, 0.4]),
        'Risk': np.random.choice(['Low', 'Intermediate', 'High'], n_samples, p=[0.5, 0.35, 0.15]),
        'T': np.random.choice(['T1a', 'T1b', 'T2', 'T3a', 'T3b'], n_samples),
        'N': np.random.choice(['N0', 'N1a', 'N1b'], n_samples, p=[0.6, 0.25, 0.15]),
        'M': np.random.choice(['M0', 'M1'], n_samples, p=[0.95, 0.05]),
        'Stage': np.random.choice(['I', 'II', 'III', 'IVA', 'IVB'], n_samples, p=[0.45, 0.25, 0.15, 0.1, 0.05]),
        'Response': np.random.choice(['Excellent', 'Indeterminate', 'Biochemical Incomplete', 
                                       'Structural Incomplete'], n_samples, p=[0.5, 0.2, 0.15, 0.15]),
        'Recurred': np.random.choice(['No', 'Yes'], n_samples, p=[0.7, 0.3])
    })

label_encoders = {}
df_encoded = df.copy()

for col in df_encoded.columns:
    if str(df_encoded[col].dtype) in ("object", "string", "str"):
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
        label_encoders[col] = le

X = df_encoded.drop("Recurred", axis=1)
y = df_encoded["Recurred"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
conf_mat = confusion_matrix(y_test, y_pred)

FEATURE_COLS = list(X.columns)
feat_imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=True).tail(10)

total = len(df)
n_yes = int((df["Recurred"] == "Yes").sum())
n_no = int((df["Recurred"] == "No").sum())

# ══════════════════════════════════════════════════════════════
#  DROPDOWN OPTIONS & LABELS
# ══════════════════════════════════════════════════════════════
OPTIONS = {
    "Gender":               ["F", "M"],
    "Smoking":              ["No", "Yes"],
    "Hx Smoking":           ["No", "Yes"],
    "Hx Radiothreapy":      ["No", "Yes"],
    "Thyroid Function":     ["Euthyroid", "Clinical Hyperthyroidism",
                             "Clinical Hypothyroidism",
                             "Subclinical Hyperthyroidism",
                             "Subclinical Hypothyroidism"],
    "Physical Examination": ["Single nodular goiter-left",
                             "Single nodular goiter-right",
                             "Multinodular goiter", "Diffuse goiter", "Normal"],
    "Adenopathy":           ["No", "Left", "Right", "Bilateral", "Extensive"],
    "Pathology":            ["Micropapillary", "Papillary", "Follicular", "Hurthel cell"],
    "Focality":             ["Uni-Focal", "Multi-Focal"],
    "Risk":                 ["Low", "Intermediate", "High"],
    "T":                    ["T1a", "T1b", "T2", "T3a", "T3b"],
    "N":                    ["N0", "N1a", "N1b"],
    "M":                    ["M0", "M1"],
    "Stage":                ["I", "II", "III", "IVA", "IVB"],
    "Response":             ["Excellent", "Indeterminate",
                             "Biochemical Incomplete", "Structural Incomplete"],
}

LABELS = {
    "Gender":               "Gender",
    "Smoking":              "Currently Smoking",
    "Hx Smoking":           "History of Smoking",
    "Hx Radiothreapy":      "History of Radiotherapy",
    "Thyroid Function":     "Thyroid Function",
    "Physical Examination": "Physical Examination",
    "Adenopathy":           "Adenopathy",
    "Pathology":            "Pathology Type",
    "Focality":             "Focality",
    "Risk":                 "Risk Level",
    "T":                    "Tumor (T Stage)",
    "N":                    "Lymph Node (N)",
    "M":                    "Metastasis (M)",
    "Stage":                "Cancer Stage",
    "Response":             "Treatment Response",
}

# Field groupings for organized form
FIELD_GROUPS = {
    "Demographics": ["Gender"],
    "Lifestyle": ["Smoking", "Hx Smoking", "Hx Radiothreapy"],
    "Clinical": ["Thyroid Function", "Physical Examination", "Adenopathy", "Pathology", "Focality"],
    "Staging": ["Risk", "T", "N", "M", "Stage", "Response"],
}

# ══════════════════════════════════════════════════════════════
#  MATPLOTLIB THEME
# ══════════════════════════════════════════════════════════════
plt.rcParams.update({
    "figure.facecolor":  C["bg"],
    "axes.facecolor":    C["card"],
    "axes.edgecolor":    C["border"],
    "axes.labelcolor":   C["text_secondary"],
    "xtick.color":       C["text_muted"],
    "ytick.color":       C["text_muted"],
    "text.color":        C["text"],
    "grid.color":        C["divider"],
    "grid.alpha":        0.3,
    "font.family":       "sans-serif",
    "font.size":         8,
})

# ══════════════════════════════════════════════════════════════
#  ROOT WINDOW SETUP
# ══════════════════════════════════════════════════════════════
root = tk.Tk()
root.title("Thyroid Cancer Recurrence Prediction System")
root.geometry("1400x850")
root.configure(bg=C["bg"])
root.minsize(1200, 700)

# Center window
root.update_idletasks()
width = root.winfo_width()
height = root.winfo_height()
x = (root.winfo_screenwidth() // 2) - (width // 2)
y = (root.winfo_screenheight() // 2) - (height // 2)
root.geometry(f'{width}x{height}+{x}+{y}')

# ══════════════════════════════════════════════════════════════
#  TTK STYLE CONFIGURATION
# ══════════════════════════════════════════════════════════════
style = ttk.Style(root)
style.theme_use("clam")

style.configure(".", background=C["bg"], foreground=C["text"])
style.configure("TFrame", background=C["bg"])
style.configure("TLabel", background=C["bg"], foreground=C["text"], font=("Segoe UI", 10))

style.configure("TCombobox",
    fieldbackground=C["card"],
    background=C["card"],
    foreground=C["text"],
    selectbackground=C["accent"],
    selectforeground="white",
    font=("Segoe UI", 10),
    arrowcolor=C["accent"],
    borderwidth=0,
    relief="flat",
    padding=8
)
style.map("TCombobox",
    fieldbackground=[("readonly", C["card"]), ("focus", C["card_hover"])],
    foreground=[("readonly", C["text"])],
    selectbackground=[("readonly", C["accent"])]
)

style.configure("Vertical.TScrollbar",
    background=C["border"],
    troughcolor=C["panel"],
    arrowcolor=C["text_muted"],
    borderwidth=0,
    width=10
)
style.map("Vertical.TScrollbar",
    background=[("active", C["accent"]), ("pressed", C["accent_dark"])]
)

# ══════════════════════════════════════════════════════════════
#  CUSTOM WIDGET CLASSES
# ══════════════════════════════════════════════════════════════
class GlowButton(tk.Canvas):
    """Custom button with glow effect"""
    def __init__(self, parent, text, command, bg_color, fg_color="white", 
                 width=140, height=42, font_size=11, icon=""):
        super().__init__(parent, width=width, height=height, 
                        bg=C["panel"], highlightthickness=0)
        
        self.command = command
        self.bg_color = bg_color
        self.fg_color = fg_color
        self.text = icon + "  " + text if icon else text
        self.width = width
        self.height = height
        self.font_size = font_size
        
        self._draw_button()
        
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<Button-1>", self._on_click)
    
    def _draw_button(self, hover=False):
        self.delete("all")
        color = self._lighten_color(self.bg_color, 20) if hover else self.bg_color
        
        # Draw rounded rectangle
        self.create_rounded_rect(4, 4, self.width-4, self.height-4, 
                                  radius=10, fill=color, outline="")
        
        # Draw text
        self.create_text(self.width//2, self.height//2, 
                        text=self.text, fill=self.fg_color,
                        font=("Segoe UI", self.font_size, "bold"))
    
    def create_rounded_rect(self, x1, y1, x2, y2, radius=10, **kwargs):
        points = [
            x1+radius, y1,
            x2-radius, y1,
            x2, y1,
            x2, y1+radius,
            x2, y2-radius,
            x2, y2,
            x2-radius, y2,
            x1+radius, y2,
            x1, y2,
            x1, y2-radius,
            x1, y1+radius,
            x1, y1,
        ]
        return self.create_polygon(points, smooth=True, **kwargs)
    
    def _lighten_color(self, color, percent):
        color = color.lstrip('#')
        r, g, b = int(color[:2], 16), int(color[2:4], 16), int(color[4:], 16)
        r = min(255, int(r + (255 - r) * percent / 100))
        g = min(255, int(g + (255 - g) * percent / 100))
        b = min(255, int(b + (255 - b) * percent / 100))
        return f'#{r:02x}{g:02x}{b:02x}'
    
    def _on_enter(self, e):
        self._draw_button(hover=True)
        self.config(cursor="hand2")
    
    def _on_leave(self, e):
        self._draw_button(hover=False)
    
    def _on_click(self, e):
        if self.command:
            self.command()


class AnimatedCard(tk.Frame):
    """Card with subtle animation effect"""
    def __init__(self, parent, **kwargs):
        super().__init__(parent, bg=C["card"], **kwargs)
        self.configure(highlightbackground=C["border"], highlightthickness=1)


class StatCard(tk.Frame):
    """Statistics card with icon and value"""
    def __init__(self, parent, icon, label, value, color, **kwargs):
        super().__init__(parent, bg=C["card"], padx=16, pady=12, **kwargs)
        self.configure(highlightbackground=C["border"], highlightthickness=1)
        
        # Icon
        tk.Label(self, text=icon, font=("Segoe UI", 20),
                fg=color, bg=C["card"]).pack(side="left", padx=(0, 12))
        
        # Text container
        text_frame = tk.Frame(self, bg=C["card"])
        text_frame.pack(side="left", fill="both", expand=True)
        
        tk.Label(text_frame, text=label, font=("Segoe UI", 9),
                fg=C["text_muted"], bg=C["card"], anchor="w").pack(fill="x")
        tk.Label(text_frame, text=str(value), font=("Segoe UI", 18, "bold"),
                fg=color, bg=C["card"], anchor="w").pack(fill="x")


# ══════════════════════════════════════════════════════════════
#  HEADER SECTION
# ══════════════════════════════════════════════════════════════
header = tk.Frame(root, bg=C["header"], height=80)
header.pack(fill="x")
header.pack_propagate(False)

# Gradient line under header
gradient_line = tk.Frame(root, bg=C["accent"], height=3)
gradient_line.pack(fill="x")

# Logo and title
title_frame = tk.Frame(header, bg=C["header"])
title_frame.pack(side="left", padx=30, pady=15)

tk.Label(title_frame, text="🩺", font=("Segoe UI", 28),
        fg=C["accent"], bg=C["header"]).pack(side="left", padx=(0, 15))

title_text_frame = tk.Frame(title_frame, bg=C["header"])
title_text_frame.pack(side="left")

tk.Label(title_text_frame, text="THYROID CANCER RECURRENCE",
        font=("Segoe UI", 18, "bold"), fg=C["text"], bg=C["header"]).pack(anchor="w")
tk.Label(title_text_frame, text="Prediction System powered by Machine Learning",
        font=("Segoe UI", 10), fg=C["text_muted"], bg=C["header"]).pack(anchor="w")

# Stats in header
stats_frame = tk.Frame(header, bg=C["header"])
stats_frame.pack(side="right", padx=30)

def create_header_stat(parent, label, value, color):
    frame = tk.Frame(parent, bg=C["header_accent"], padx=18, pady=8)
    frame.pack(side="left", padx=6)
    tk.Label(frame, text=label, font=("Segoe UI", 8, "bold"),
            fg=C["text_muted"], bg=C["header_accent"]).pack()
    tk.Label(frame, text=str(value), font=("Segoe UI", 16, "bold"),
            fg=color, bg=C["header_accent"]).pack()

create_header_stat(stats_frame, "MODEL ACCURACY", f"{acc*100:.1f}%", C["success"])
create_header_stat(stats_frame, "TOTAL PATIENTS", str(total), C["accent"])
create_header_stat(stats_frame, "RECURRED", str(n_yes), C["danger"])
create_header_stat(stats_frame, "NO RECURRENCE", str(n_no), C["success"])

# ══════════════════════════════════════════════════════════════
#  MAIN CONTENT AREA
# ══════════════════════════════════════════════════════════════
main = tk.Frame(root, bg=C["bg"])
main.pack(fill="both", expand=True, padx=15, pady=15)

# ────────────────────────────────────────────────────────────
#  LEFT PANEL - Patient Input Form
# ────────────────────────────────────────────────────────────
left_panel = tk.Frame(main, bg=C["panel"], width=380)
left_panel.pack(side="left", fill="y", padx=(0, 15))
left_panel.pack_propagate(False)

# Panel header
panel_header = tk.Frame(left_panel, bg=C["panel"], pady=15)
panel_header.pack(fill="x", padx=20)

tk.Label(panel_header, text="📋  PATIENT DATA INPUT",
        font=("Segoe UI", 12, "bold"), fg=C["accent"], bg=C["panel"]).pack(anchor="w")
tk.Label(panel_header, text="Enter clinical parameters for prediction",
        font=("Segoe UI", 9), fg=C["text_muted"], bg=C["panel"]).pack(anchor="w", pady=(4, 0))

# Divider
tk.Frame(left_panel, bg=C["divider"], height=1).pack(fill="x", padx=20)

# Scrollable form area
canvas_container = tk.Frame(left_panel, bg=C["panel"])
canvas_container.pack(fill="both", expand=True)

canvas = tk.Canvas(canvas_container, bg=C["panel"], highlightthickness=0)
scrollbar = ttk.Scrollbar(canvas_container, orient="vertical", command=canvas.yview)
canvas.configure(yscrollcommand=scrollbar.set)

scrollbar.pack(side="right", fill="y")
canvas.pack(side="left", fill="both", expand=True)

form_frame = tk.Frame(canvas, bg=C["panel"], padx=20, pady=10)
canvas_window = canvas.create_window((0, 0), window=form_frame, anchor="nw")

def configure_scroll(event):
    canvas.configure(scrollregion=canvas.bbox("all"))

def configure_canvas_width(event):
    canvas.itemconfig(canvas_window, width=event.width)

form_frame.bind("<Configure>", configure_scroll)
canvas.bind("<Configure>", configure_canvas_width)

# Mouse wheel scrolling
def on_mousewheel(event):
    canvas.yview_scroll(int(-1*(event.delta/120)), "units")

canvas.bind_all("<MouseWheel>", on_mousewheel)

# ── Form Widgets ──
widgets = {}

def create_section_header(parent, title, icon):
    """Create a section header in the form"""
    frame = tk.Frame(parent, bg=C["panel"], pady=10)
    frame.pack(fill="x")
    
    tk.Label(frame, text=f"{icon}  {title}", font=("Segoe UI", 10, "bold"),
            fg=C["accent_light"], bg=C["panel"]).pack(anchor="w")
    tk.Frame(frame, bg=C["divider"], height=1).pack(fill="x", pady=(6, 0))

def create_field_label(parent, text, required=False):
    """Create a field label"""
    frame = tk.Frame(parent, bg=C["panel"])
    frame.pack(fill="x", pady=(10, 3))
    
    tk.Label(frame, text=text, font=("Segoe UI", 9, "bold"),
            fg=C["text_secondary"], bg=C["panel"]).pack(side="left")
    
    if required:
        tk.Label(frame, text="*", font=("Segoe UI", 9, "bold"),
                fg=C["danger"], bg=C["panel"]).pack(side="left")

def create_entry(parent, key, default="45"):
    """Create a styled entry field"""
    var = tk.StringVar(value=default)
    
    entry_frame = tk.Frame(parent, bg=C["border"], padx=1, pady=1)
    entry_frame.pack(fill="x")
    
    entry = tk.Entry(entry_frame, textvariable=var,
                    bg=C["card"], fg=C["text"],
                    insertbackground=C["accent"],
                    relief="flat", font=("Segoe UI", 11),
                    highlightthickness=0)
    entry.pack(fill="x", ipady=8, padx=1, pady=1)
    
    # Hover effects
    def on_enter(e):
        entry_frame.configure(bg=C["accent"])
    def on_leave(e):
        entry_frame.configure(bg=C["border"])
    
    entry.bind("<Enter>", on_enter)
    entry.bind("<Leave>", on_leave)
    
    widgets[key] = var

def create_combobox(parent, key, options):
    """Create a styled combobox"""
    var = tk.StringVar(value=options[0])
    
    combo_frame = tk.Frame(parent, bg=C["border"], padx=1, pady=1)
    combo_frame.pack(fill="x")
    
    combo = ttk.Combobox(combo_frame, textvariable=var, values=options,
                         state="readonly", font=("Segoe UI", 10))
    combo.pack(fill="x", ipady=4)
    
    widgets[key] = var

# Build the form with sections
section_icons = {
    "Demographics": "👤",
    "Lifestyle": "🚬", 
    "Clinical": "🔬",
    "Staging": "📊"
}

# Age field first
create_section_header(form_frame, "Demographics", "👤")
create_field_label(form_frame, "Age", required=True)
create_entry(form_frame, "Age", "45")

# Gender after age
create_field_label(form_frame, "Gender", required=True)
create_combobox(form_frame, "Gender", OPTIONS["Gender"])

# Other sections
for section, fields in FIELD_GROUPS.items():
    if section == "Demographics":
        continue  # Already handled
    
    create_section_header(form_frame, section, section_icons[section])
    
    for field in fields:
        create_field_label(form_frame, LABELS[field])
        create_combobox(form_frame, field, OPTIONS[field])

# ── Action Buttons ──
button_frame = tk.Frame(left_panel, bg=C["panel"], pady=15)
button_frame.pack(fill="x", padx=20)

tk.Frame(left_panel, bg=C["divider"], height=1).pack(fill="x", padx=20, before=button_frame)

predict_btn = GlowButton(button_frame, "PREDICT", lambda: run_predict(),
                         C["accent"], width=160, height=45, icon="🔍")
predict_btn.pack(side="left", padx=(0, 10))

reset_btn = GlowButton(button_frame, "RESET", lambda: do_reset(),
                       C["border_light"], width=120, height=45, icon="↺")
reset_btn.pack(side="left")

# ────────────────────────────────────────────────────────────
#  RIGHT PANEL - Results & Visualizations
# ────────────────────────────────────────────────────────────
right_panel = tk.Frame(main, bg=C["bg"])
right_panel.pack(side="right", fill="both", expand=True)

# ── Prediction Result Card ──
result_card = tk.Frame(right_panel, bg=C["card"], pady=20)
result_card.pack(fill="x", pady=(0, 15))
result_card.configure(highlightbackground=C["border"], highlightthickness=1)

result_inner = tk.Frame(result_card, bg=C["card"])
result_inner.pack(expand=True)

result_icon = tk.Label(result_inner, text="🔮", font=("Segoe UI", 40), bg=C["card"])
result_icon.pack()

result_title = tk.Label(result_inner, text="AWAITING PREDICTION",
                        font=("Segoe UI", 16, "bold"), fg=C["text_muted"], bg=C["card"])
result_title.pack(pady=(5, 0))

result_subtitle = tk.Label(result_inner, text="Complete the patient form and click Predict",
                           font=("Segoe UI", 10), fg=C["text_muted"], bg=C["card"])
result_subtitle.pack(pady=(5, 0))

# Probability bars
prob_frame = tk.Frame(result_card, bg=C["card"], pady=15)
prob_frame.pack(fill="x", padx=40)

probability_bars = {}

def create_probability_bar(parent, key, label, color):
    """Create an animated probability bar"""
    row = tk.Frame(parent, bg=C["card"], pady=5)
    row.pack(fill="x")
    
    # Label
    tk.Label(row, text=label, font=("Segoe UI", 10, "bold"),
            fg=C["text_secondary"], bg=C["card"], width=20, anchor="w").pack(side="left")
    
    # Bar track
    track = tk.Frame(row, bg=C["border"], height=20, width=300)
    track.pack(side="left", padx=10)
    track.pack_propagate(False)
    
    # Bar fill
    fill = tk.Frame(track, bg=color, height=20, width=0)
    fill.place(x=0, y=0, relheight=1)
    
    # Percentage label
    pct_label = tk.Label(row, text="0.0%", font=("Segoe UI", 11, "bold"),
                         fg=color, bg=C["card"], width=8)
    pct_label.pack(side="left")
    
    probability_bars[key] = {"track": track, "fill": fill, "label": pct_label, "color": color}

create_probability_bar(prob_frame, "recurrence", "Recurrence Risk", C["danger"])
create_probability_bar(prob_frame, "safe", "No Recurrence", C["success"])

def update_probability_bars(p_yes, p_no):
    """Update the probability bars with animation"""
    bar_width = 300
    
    for key, value in [("recurrence", p_yes), ("safe", p_no)]:
        bar = probability_bars[key]
        target_width = int(bar_width * value / 100)
        bar["fill"].place(x=0, y=0, relheight=1, width=target_width)
        bar["label"].config(text=f"{value:.1f}%")

# ── Charts Grid ──
charts_frame = tk.Frame(right_panel, bg=C["bg"])
charts_frame.pack(fill="both", expand=True)

# Create figure with subplots
fig = Figure(figsize=(12, 7), dpi=100)
fig.patch.set_facecolor(C["bg"])
fig.subplots_adjust(hspace=0.45, wspace=0.35, left=0.06, right=0.96, top=0.93, bottom=0.08)

# Create 6 subplots (2 rows x 3 columns)
axes = []
for i in range(6):
    ax = fig.add_subplot(2, 3, i + 1)
    ax.set_facecolor(C["card"])
    for spine in ax.spines.values():
        spine.set_edgecolor(C["border"])
        spine.set_linewidth(0.5)
    axes.append(ax)

# ── Chart Drawing Functions ──
def draw_donut_chart():
    """Dataset distribution donut chart"""
    ax = axes[0]
    ax.clear()
    ax.set_facecolor(C["card"])
    
    sizes = [n_yes, n_no]
    colors = [C["danger"], C["success"]]
    explode = (0.02, 0.02)
    
    wedges, texts, autotexts = ax.pie(sizes, explode=explode, colors=colors,
                                       autopct='%1.1f%%', startangle=90,
                                       wedgeprops=dict(width=0.5, edgecolor=C["bg"], linewidth=2),
                                       textprops=dict(color=C["text"], fontsize=9, fontweight='bold'))
    
    # Center text
    ax.text(0, 0, f"{total}\nPatients", ha='center', va='center',
           fontsize=11, fontweight='bold', color=C["text"])
    
    ax.set_title("Dataset Distribution", fontsize=11, fontweight='bold', 
                color=C["text"], pad=12)
    ax.legend(["Recurred", "No Recurrence"], loc="lower center", fontsize=8,
             facecolor=C["card"], edgecolor=C["border"], labelcolor=C["text"],
             ncol=2, bbox_to_anchor=(0.5, -0.12))
    
    for spine in ax.spines.values():
        spine.set_edgecolor(C["border"])

def draw_feature_importance():
    """Top 10 feature importance horizontal bar chart"""
    ax = axes[1]
    ax.clear()
    ax.set_facecolor(C["card"])
    
    # Create gradient colors
    n = len(feat_imp)
    colors = [plt.cm.Blues(0.4 + 0.6 * i / n) for i in range(n)]
    
    bars = ax.barh(range(len(feat_imp)), feat_imp.values, color=colors, 
                   height=0.6, edgecolor=C["border"], linewidth=0.5)
    
    ax.set_yticks(range(len(feat_imp)))
    ax.set_yticklabels(feat_imp.index, fontsize=8)
    ax.set_xlabel("Importance Score", fontsize=9, color=C["text_secondary"])
    ax.set_title("Feature Importance (Top 10)", fontsize=11, fontweight='bold',
                color=C["text"], pad=12)
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, feat_imp.values)):
        ax.text(val + 0.005, i, f'{val:.3f}', va='center', fontsize=7, color=C["text_muted"])
    
    ax.grid(axis='x', alpha=0.2, color=C["border"])
    ax.set_xlim(0, max(feat_imp.values) * 1.15)
    
    for spine in ax.spines.values():
        spine.set_edgecolor(C["border"])

def draw_risk_distribution():
    """Risk level distribution"""
    ax = axes[2]
    ax.clear()
    ax.set_facecolor(C["card"])
    
    risk_counts = df["Risk"].value_counts()
    risk_order = ["Low", "Intermediate", "High"]
    risk_counts = risk_counts.reindex([r for r in risk_order if r in risk_counts.index])
    
    colors_map = {"Low": C["success"], "Intermediate": C["warning"], "High": C["danger"]}
    colors = [colors_map.get(x, C["accent"]) for x in risk_counts.index]
    
    bars = ax.bar(risk_counts.index, risk_counts.values, color=colors, 
                  width=0.6, edgecolor=C["bg"], linewidth=2)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + 2,
               f'{int(height)}', ha='center', fontsize=9, fontweight='bold', color=C["text"])
    
    ax.set_title("Risk Level Distribution", fontsize=11, fontweight='bold',
                color=C["text"], pad=12)
    ax.set_ylabel("Patient Count", fontsize=9, color=C["text_secondary"])
    ax.tick_params(axis='x', labelsize=9)
    ax.set_ylim(0, max(risk_counts.values) * 1.15)
    
    for spine in ax.spines.values():
        spine.set_edgecolor(C["border"])

def draw_stage_distribution():
    """Cancer stage distribution"""
    ax = axes[3]
    ax.clear()
    ax.set_facecolor(C["card"])
    
    stage_counts = df["Stage"].value_counts()
    stage_order = ["I", "II", "III", "IVA", "IVB"]
    stage_counts = stage_counts.reindex([s for s in stage_order if s in stage_counts.index])
    
    # Gradient from green to red based on severity
    n = len(stage_counts)
    colors = [plt.cm.RdYlGn_r(0.2 + 0.7 * i / max(n-1, 1)) for i in range(n)]
    
    bars = ax.bar(stage_counts.index, stage_counts.values, color=colors,
                  width=0.6, edgecolor=C["bg"], linewidth=2)
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + 2,
               f'{int(height)}', ha='center', fontsize=9, fontweight='bold', color=C["text"])
    
    ax.set_title("Cancer Stage Distribution", fontsize=11, fontweight='bold',
                color=C["text"], pad=12)
    ax.set_ylabel("Patient Count", fontsize=9, color=C["text_secondary"])
    ax.set_xlabel("Stage", fontsize=9, color=C["text_secondary"])
    ax.tick_params(axis='x', labelsize=9)
    ax.set_ylim(0, max(stage_counts.values) * 1.15)
    
    for spine in ax.spines.values():
        spine.set_edgecolor(C["border"])

def draw_pathology_distribution():
    """Pathology type distribution"""
    ax = axes[4]
    ax.clear()
    ax.set_facecolor(C["card"])
    
    path_counts = df["Pathology"].value_counts()
    colors = [C["accent"], C["purple"], C["cyan"], C["warning"]][:len(path_counts)]
    
    bars = ax.barh(range(len(path_counts)), path_counts.values, 
                   color=colors, height=0.6, edgecolor=C["bg"], linewidth=2)
    
    ax.set_yticks(range(len(path_counts)))
    ax.set_yticklabels(path_counts.index, fontsize=9)
    
    for i, (bar, val) in enumerate(zip(bars, path_counts.values)):
        ax.text(val + 2, i, f'{int(val)}', va='center', fontsize=9, 
               fontweight='bold', color=C["text"])
    
    ax.set_title("Pathology Type Distribution", fontsize=11, fontweight='bold',
                color=C["text"], pad=12)
    ax.set_xlabel("Patient Count", fontsize=9, color=C["text_secondary"])
    ax.set_xlim(0, max(path_counts.values) * 1.15)
    
    for spine in ax.spines.values():
        spine.set_edgecolor(C["border"])

def draw_prediction_gauge(p_yes=0, p_no=0, prediction=None):
    """Prediction confidence gauge"""
    ax = axes[5]
    ax.clear()
    ax.set_facecolor(C["card"])
    
    if prediction is None:
        ax.text(0.5, 0.5, "🔮\n\nRun Prediction\nto see results",
               ha='center', va='center', fontsize=12, color=C["text_muted"],
               transform=ax.transAxes)
        ax.axis('off')
    else:
        # Create pie chart showing prediction confidence
        sizes = [p_yes, p_no]
        colors = [C["danger"], C["success"]]
        explode = (0.05, 0.05)
        
        wedges, texts, autotexts = ax.pie(sizes, explode=explode, colors=colors,
                                           autopct='%1.1f%%', startangle=90,
                                           wedgeprops=dict(edgecolor=C["bg"], linewidth=2),
                                           textprops=dict(color=C["text"], fontsize=10, fontweight='bold'))
        
        # Center label
        if prediction == "Yes":
            center_text = "⚠️\nHIGH\nRISK"
            center_color = C["danger"]
        else:
            center_text = "✅\nLOW\nRISK"
            center_color = C["success"]
        
        ax.text(0, 0, center_text, ha='center', va='center',
               fontsize=10, fontweight='bold', color=center_color)
        
        ax.legend(["Recurrence", "Safe"], loc="lower center", fontsize=8,
                 facecolor=C["card"], edgecolor=C["border"], labelcolor=C["text"],
                 ncol=2, bbox_to_anchor=(0.5, -0.08))
    
    ax.set_title("Prediction Confidence", fontsize=11, fontweight='bold',
                color=C["text"], pad=12)
    
    for spine in ax.spines.values():
        spine.set_edgecolor(C["border"])

# Draw initial charts
draw_donut_chart()
draw_feature_importance()
draw_risk_distribution()
draw_stage_distribution()
draw_pathology_distribution()
draw_prediction_gauge()

# Embed matplotlib figure
chart_canvas = FigureCanvasTkAgg(fig, master=charts_frame)
chart_canvas.draw()
chart_canvas.get_tk_widget().pack(fill="both", expand=True)
chart_canvas.get_tk_widget().configure(bg=C["bg"])

# ══════════════════════════════════════════════════════════════
#  PREDICTION LOGIC
# ══════════════════════════════════════════════════════════════
def run_predict():
    """Run the prediction model"""
    # Validate age
    try:
        age_val = int(widgets["Age"].get())
        if not (1 <= age_val <= 120):
            raise ValueError
    except ValueError:
        messagebox.showerror("Input Error", "Please enter a valid age between 1 and 120.")
        return
    
    # Build input row
    row = {"Age": age_val}
    for field in OPTIONS:
        raw = widgets[field].get()
        if field in label_encoders:
            try:
                row[field] = label_encoders[field].transform([raw])[0]
            except Exception:
                messagebox.showerror("Error", f"Unknown value for {field}: {raw}")
                return
        else:
            row[field] = raw
    
    # Make prediction
    inp = pd.DataFrame([row])[FEATURE_COLS]
    pred = model.predict(inp)[0]
    proba = model.predict_proba(inp)[0]
    
    classes = list(label_encoders["Recurred"].classes_)
    recurred_label = label_encoders["Recurred"].inverse_transform([pred])[0]
    p_yes = proba[classes.index("Yes")] * 100
    p_no = proba[classes.index("No")] * 100
    
    # Update result card
    if recurred_label == "Yes":
        result_icon.config(text="⚠️")
        result_title.config(text="HIGH RECURRENCE RISK DETECTED", fg=C["danger"])
        result_subtitle.config(text=f"The model predicts thyroid cancer recurrence with {p_yes:.1f}% confidence",
                              fg=C["danger_light"])
        result_card.configure(highlightbackground=C["danger"], highlightthickness=2)
    else:
        result_icon.config(text="✅")
        result_title.config(text="LOW RECURRENCE RISK", fg=C["success"])
        result_subtitle.config(text=f"The model predicts no recurrence with {p_no:.1f}% confidence",
                              fg=C["success_light"])
        result_card.configure(highlightbackground=C["success"], highlightthickness=2)
    
    # Update probability bars
    update_probability_bars(p_yes, p_no)
    
    # Update prediction gauge chart
    draw_prediction_gauge(p_yes, p_no, recurred_label)
    chart_canvas.draw()

def do_reset():
    """Reset all form fields and results"""
    # Reset form fields
    widgets["Age"].set("45")
    for key in OPTIONS:
        widgets[key].set(OPTIONS[key][0])
    
    # Reset result card
    result_icon.config(text="🔮")
    result_title.config(text="AWAITING PREDICTION", fg=C["text_muted"])
    result_subtitle.config(text="Complete the patient form and click Predict", fg=C["text_muted"])
    result_card.configure(highlightbackground=C["border"], highlightthickness=1)
    
    # Reset probability bars
    update_probability_bars(0, 0)
    
    # Reset prediction gauge
    draw_prediction_gauge()
    chart_canvas.draw()

# ══════════════════════════════════════════════════════════════
#  FOOTER
# ══════════════════════════════════════════════════════════════
footer = tk.Frame(root, bg=C["header"], height=35)
footer.pack(fill="x", side="bottom")
footer.pack_propagate(False)

tk.Label(footer, text="⚕️  For educational and research purposes only — Not a substitute for professional medical diagnosis",
        font=("Segoe UI", 9), fg=C["text_muted"], bg=C["header"]).pack(expand=True)

# ══════════════════════════════════════════════════════════════
#  FINAL SETUP & RUN
# ══════════════════════════════════════════════════════════════
root.update()
root.update_idletasks()

# Bring window to front
root.lift()
root.attributes('-topmost', True)
root.after(100, lambda: root.attributes('-topmost', False))
root.focus_force()

root.mainloop()