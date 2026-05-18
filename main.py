import argparse
import json
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

try:
    import jieba
except ImportError:
    jieba = None

try:
    from gensim.models import Word2Vec
except ImportError:
    Word2Vec = None

try:
    import matplotlib.pyplot as plt
    import networkx as nx
    # 设置 matplotlib 支持中文显示
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
except ImportError:
    plt = None
    nx = None


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
CORPUS_PATH = DATA_DIR / "西游记.txt"
CHARACTERS_PATH = DATA_DIR / "characters.txt"
STOPWORDS_PATH = DATA_DIR / "stopwords.txt"
LAST_REPORT_PATH = OUTPUT_DIR / "last_run_report.txt"
LAST_RESULT_PATH = OUTPUT_DIR / "last_run_result.json"

DEFAULT_PAIRS = [
    ("唐僧", "孙悟空"),
    ("孙悟空", "猪八戒"),
    ("唐僧", "沙僧"),
    ("孙悟空", "观音菩萨"),
    ("牛魔王", "铁扇公主"),
]


def read_nonempty_lines(path: Path):
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def load_characters(path: Path):
    characters = read_nonempty_lines(path)
    return characters or ["唐僧", "孙悟空", "猪八戒", "沙僧"]


def load_stopwords():
    return set(read_nonempty_lines(STOPWORDS_PATH))


def is_valid_token(token: str, characters: set[str]) -> bool:
    token = token.strip()
    if not token:
        return False
    if token in characters:
        return True
    if len(token) == 1 and not token.isalnum():
        return False
    return any(ch.isalnum() or "\u4e00" <= ch <= "\u9fff" for ch in token)


class CorpusIterable:
    """
    可重复迭代的语料生成器类。
    由于 Word2Vec 多轮训练 (epochs) 需要反复遍历语料，
    普通 yield 生成器只能遍历一次，因此必须实现 __iter__，每次调用重新打开文件流式读取。
    """
    def __init__(self, corpus_path: Path, characters_path: Path):
        self.corpus_path = corpus_path
        self.characters = set(load_characters(characters_path))
        self.stopwords = load_stopwords()
        
        # 尝试开启 jieba 的并行分词
        if jieba and hasattr(jieba, 'enable_parallel'):
            try:
                jieba.enable_parallel(4)
            except Exception:
                pass

    def __iter__(self):
        with open(self.corpus_path, 'r', encoding='utf-8-sig', errors='ignore') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                    
                tokens = list(jieba.cut(line, cut_all=False)) if jieba else line.split()
                cleaned = []
                for token in tokens:
                    token = token.strip().lower()
                    if token in self.stopwords:
                        continue
                    # 只要是纯中文字符或者字母数字就保留，不强制要求在名单内，从而既支持角色也支持词
                    if any(ch.isalnum() or "\u4e00" <= ch <= "\u9fff" for ch in token):
                        cleaned.append(token)
                if cleaned:
                    yield cleaned


def train_model(corpus_path: Path, characters_path: Path):
    if not Word2Vec:
        raise RuntimeError("未安装 gensim，无法执行模型训练。请先执行 pip install gensim")
        
    # 实例化可重复迭代的语料类
    sentences_iterable = CorpusIterable(corpus_path, characters_path)
    
    return Word2Vec(
        sentences=sentences_iterable,
        vector_size=100,  # 按照你幻灯片里的 size=100 调整
        window=5,         # 按照幻灯片里的 window=5 调整
        min_count=1,
        workers=4,        # 开启多线程训练加速
        sg=0,             # 幻灯片里 sg=0 (CBOW)
        epochs=10,        # 幻灯片里 iter=10
        seed=42,
    )


def parse_custom_pairs(pairs_str: str) -> list:
    pairs = []
    for pair_str in pairs_str.split(','):
        pair_str = pair_str.strip()
        if not pair_str: 
            continue
        if '-' in pair_str:
            parts = pair_str.split('-')
        elif ' ' in pair_str:
            parts = pair_str.split()
        else:
            continue
        if len(parts) >= 2:
            pairs.append((parts[0].strip(), parts[1].strip()))
    return pairs

def build_result(target: str, corpus_path: Path, characters_path: Path, model_path: Path = None, custom_pairs: list = None):
    characters = set(load_characters(characters_path))
    
    # 如果指定了本地模型，直接加载；否则重新训练
    if model_path and model_path.exists():
        model = Word2Vec.load(str(model_path))
        mode = "loaded_model"
    else:
        model = train_model(corpus_path, characters_path)
        mode = "trained"

    top_related_words = []
    top_related_chars = []
    target_vector = None
    if target in model.wv:
        # 获取词向量 (为了展示不至于太长，我们只取前10维展示)
        vector = model.wv[target]
        target_vector = [round(float(v), 4) for v in vector[:10]]
        
        # 1. 完全还原幻灯片：直接取最相似的5个词，不过滤是否是人名
        for word, score in model.wv.most_similar(target, topn=5):
            top_related_words.append([word, round(float(score), 4)])
            
        # 2. 专门提取最相关的3个角色
        candidate_count = min(max(len(model.wv), 100), 1000)
        for word, score in model.wv.most_similar(target, topn=candidate_count):
            if word == target or word not in characters:
                continue
            top_related_chars.append([word, round(float(score), 4)])
            if len(top_related_chars) >= 3:
                break

    pair_similarity = {}
    pairs_to_check = custom_pairs if custom_pairs is not None else DEFAULT_PAIRS
    for left, right in pairs_to_check:
        key = f"{left} vs {right}"
        if left in model.wv and right in model.wv:
            pair_similarity[key] = round(float(model.wv.similarity(left, right)), 4)
        else:
            pair_similarity[key] = None

    return {
        "mode": mode,
        "dataset": str(corpus_path.relative_to(BASE_DIR)) if corpus_path.is_relative_to(BASE_DIR) else str(corpus_path),
        "target": target,
        "target_vector": target_vector,
        "top_related_words": top_related_words,
        "top_related_chars": top_related_chars,
        "pair_similarity": pair_similarity,
        "model": model, # 传递给画图函数
        "characters": characters,
    }


def generate_analysis_text(result: dict) -> str:
    target = result['target']
    # 智能分析应该基于“角色”而不是普通的词
    top = result.get('top_related_chars', [])
    if not top:
        return "【智能分析结论】\n当前目标在语料中未找到足够多的关联角色，无法生成深度羁绊分析。"
    
    best_match = top[0][0]
    score = top[0][1]
    
    text = "【智能分析结论】\n"
    text += f"1. 核心羁绊：在所有的角色中，与“{target}”关联最紧密的人物是“{best_match}”（亲密度：{score:.4f}）。\n"
    
    if score > 0.9:
        text += f"   解读：这表明在当前小说文本中，{target} 和 {best_match} 的命运轨迹、互动场景或共同出场频率极高。\n"
    elif score > 0.7:
        text += f"   解读：这表明两人有较多交集，在特定的剧情分支中经常一起出现。\n"
    else:
        text += f"   解读：两人有一定交集，但联系不算特别紧密。\n"
        
    if len(top) >= 2:
        other_chars = " 和 ".join([item[0] for item in top[1:]])
        text += f"2. 社交圈层：除了 {best_match}，{target} 的主要角色交集还包括 {other_chars}。\n"
        
    return text


def format_report(result: dict):
    lines = [
        "Gensim 人物关系分析报告",
        "=" * 28,
        "",
        f"分析数据集: {result['dataset']}",
        f"核心分析目标: {result['target']}",
        "",
        f"与【{result['target']}】最密切的前 5 个词:",
    ]
    if result["top_related_words"]:
        for index, item in enumerate(result["top_related_words"], start=1):
            lines.append(f"  {index}. {item[0]} (相似度: {item[1]:.4f})")
    else:
        lines.append("  1. 无可用结果 (目标可能未在语料中出现)")

    lines.extend(["", f"与【{result['target']}】最密切的前 3 个角色:"])
    if result["top_related_chars"]:
        for index, item in enumerate(result["top_related_chars"], start=1):
            lines.append(f"  {index}. {item[0]} (相似度: {item[1]:.4f})")
    else:
        lines.append("  1. 未找到匹配的角色 (可能关联度太低)")

    lines.extend(["", "指定人物组合亲密度对决:"])
    for key, value in result["pair_similarity"].items():
        display = "人物不存在" if value is None else f"{value:.4f}"
        lines.append(f"  - {key}: {display}")
        
    if result.get("target_vector"):
        lines.extend(["", "-" * 28, f"【{result['target']}】的词嵌入 (展示前10维):"])
        vec_str = ", ".join(f"{v:.4f}" for v in result["target_vector"])
        lines.append(f"[{vec_str}, ...]")
        
    lines.extend(["", "-" * 28, generate_analysis_text(result)])
    return "\n".join(lines)


def plot_similarity_bar(result: dict):
    if not plt or not result.get("top_related_chars"):
        return
        
    target = result["target"]
    names = [item[0] for item in result["top_related_chars"]]
    scores = [item[1] for item in result["top_related_chars"]]
    
    plt.figure(figsize=(8, 5))
    bars = plt.bar(names, scores, color='#4c72b0')
    plt.title(f"与【{target}】最相关的人物相似度", fontsize=14, pad=15)
    plt.xlabel("人物名称", fontsize=12)
    plt.ylabel("Word2Vec 余弦相似度", fontsize=12)
    plt.ylim(min(scores) * 0.95 if scores else 0, max(scores) * 1.02 if scores else 1)
    
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval, f"{yval:.4f}", va='bottom', ha='center')
        
    plt.tight_layout()
    plt.show(block=False)


def plot_network_graph(result: dict):
    if not nx or not plt:
        return
        
    model = result["model"]
    characters = result["characters"]
    
    G = nx.Graph()
    # 过滤出在模型词表中的人物
    valid_chars = [c for c in characters if c in model.wv]
    
    for i in range(len(valid_chars)):
        for j in range(i + 1, len(valid_chars)):
            c1, c2 = valid_chars[i], valid_chars[j]
            sim = model.wv.similarity(c1, c2)
            # 只有相似度大于 0.8 才连线，避免网太密
            if sim > 0.8:
                G.add_edge(c1, c2, weight=float(sim))
                
    if not G.nodes:
        messagebox.showinfo("提示", "语料太少或人物关联度过低，无法生成有效的关系网。")
        return
        
    plt.figure(figsize=(9, 7))
    # 根据权重设置边的粗细
    edges = G.edges(data=True)
    weights = [(d['weight'] - 0.8) * 15 for u, v, d in edges] 
    
    pos = nx.spring_layout(G, k=0.5, seed=42)
    nx.draw_networkx_nodes(G, pos, node_size=2500, node_color='#8ebad9', edgecolors='#2b5b84', linewidths=2)
    nx.draw_networkx_edges(G, pos, width=weights, edge_color='#a6cee3', alpha=0.7)
    nx.draw_networkx_labels(G, pos, font_size=11, font_family='SimHei', font_weight='bold')
    
    plt.title("小说人物整体社交关系网络图\n(连线越粗代表羁绊越深)", fontsize=15, pad=15)
    plt.axis('off')
    plt.tight_layout()
    plt.show(block=False)


def save_outputs(result: dict, report: str):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # 保存 JSON 时移除不能被序列化的字段
    safe_result = {k: v for k, v in result.items() if k not in ["model", "characters"]}
    LAST_RESULT_PATH.write_text(json.dumps(safe_result, ensure_ascii=False, indent=2), encoding="utf-8")
    LAST_REPORT_PATH.write_text(report, encoding="utf-8")


class AnalyzerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Gensim 人物关系分析工具")
        self.root.geometry("980x720")
        self.current_result = None

        self.status_var = tk.StringVar(value="准备就绪：请确认文件路径，选择目标人物并点击“▶ 运行分析”。")
        self.target_var = tk.StringVar(value="")
        self.pairs_var = tk.StringVar(value="唐僧-孙悟空, 孙悟空-猪八戒, 唐僧-沙僧, 孙悟空-观音菩萨, 牛魔王-铁扇公主")
        
        self.corpus_path_var = tk.StringVar(value=str(CORPUS_PATH))
        self.char_path_var = tk.StringVar(value=str(CHARACTERS_PATH))
        self.model_path_var = tk.StringVar(value="")

        self.build_layout()
        self.update_character_dropdown()

    def build_layout(self):
        wrapper = ttk.Frame(self.root, padding=16)
        wrapper.pack(fill="both", expand=True)

        title = ttk.Label(wrapper, text="小说人物关系分析", font=("Microsoft YaHei UI", 18, "bold"))
        title.pack(anchor="w")

        desc = ttk.Label(
            wrapper,
            text="基于 jieba 分词与 Gensim Word2Vec 模型的分析工具。",
            font=("Microsoft YaHei UI", 10),
        )
        desc.pack(anchor="w", pady=(6, 12))

        # ---- 文件配置区 ----
        file_frame = ttk.LabelFrame(wrapper, text="输入配置", padding=10)
        file_frame.pack(fill="x", pady=(0, 15))
        
        # 语料文件
        row1 = ttk.Frame(file_frame)
        row1.pack(fill="x", pady=2)
        ttk.Label(row1, text="小说文本:", width=10).pack(side="left")
        ttk.Entry(row1, textvariable=self.corpus_path_var).pack(side="left", fill="x", expand=True, padx=5)
        ttk.Button(row1, text="浏览...", command=lambda: self.browse_file(self.corpus_path_var)).pack(side="left")
        
        # 人物名单
        row2 = ttk.Frame(file_frame)
        row2.pack(fill="x", pady=2)
        ttk.Label(row2, text="人物名单:", width=10).pack(side="left")
        ttk.Entry(row2, textvariable=self.char_path_var).pack(side="left", fill="x", expand=True, padx=5)
        ttk.Button(row2, text="浏览...", command=lambda: self.browse_file(self.char_path_var, is_char=True)).pack(side="left")
        
        # 模型文件（可选）
        row3 = ttk.Frame(file_frame)
        row3.pack(fill="x", pady=2)
        ttk.Label(row3, text="已有模型:", width=10).pack(side="left")
        ttk.Entry(row3, textvariable=self.model_path_var).pack(side="left", fill="x", expand=True, padx=5)
        ttk.Button(row3, text="浏览...", command=lambda: self.browse_file(self.model_path_var, filetypes=[("Model Files", "*.model"), ("All Files", "*.*")])).pack(side="left")
        ttk.Label(row3, text="（可选，指定则跳过训练）", foreground="gray").pack(side="left", padx=5)

        # ---- 分析参数区 ----
        param_frame = ttk.LabelFrame(wrapper, text="分析参数", padding=10)
        param_frame.pack(fill="x", pady=(0, 15))
        
        row_p1 = ttk.Frame(param_frame)
        row_p1.pack(fill="x", pady=2)
        ttk.Label(row_p1, text="分析目标:", width=10).pack(side="left")
        self.char_combo = ttk.Combobox(
            row_p1,
            textvariable=self.target_var,
            state="normal",  # 改为 normal，允许用户自己输入任意词
            width=16,
        )
        self.char_combo.pack(side="left", padx=(5, 12))
        ttk.Label(row_p1, text="（可从下拉框选角色，也可手动输入任意词）", foreground="gray").pack(side="left")
        
        row_p2 = ttk.Frame(param_frame)
        row_p2.pack(fill="x", pady=2)
        ttk.Label(row_p2, text="对比组合:", width=10).pack(side="left")
        ttk.Entry(row_p2, textvariable=self.pairs_var).pack(side="left", fill="x", expand=True, padx=5)
        ttk.Label(row_p2, text="格式: A-B, C-D (用逗号分隔)", foreground="gray").pack(side="left")

        # ---- 控制区 ----
        control_frame = ttk.Frame(wrapper)
        control_frame.pack(fill="x", pady=(0, 10))

        self.run_btn = ttk.Button(control_frame, text="▶ 运行分析", command=self.run_analysis_async)
        self.run_btn.pack(side="left", padx=4)
        
        self.save_model_btn = ttk.Button(control_frame, text="💾 保存模型", command=self.save_model, state="disabled")
        self.save_model_btn.pack(side="left", padx=4)
        
        self.bar_btn = ttk.Button(control_frame, text="📊 相似度柱状图", command=self.show_bar_chart, state="disabled")
        self.bar_btn.pack(side="left", padx=4)
        
        self.net_btn = ttk.Button(control_frame, text="🕸️ 社交网络图", command=self.show_network_chart, state="disabled")
        self.net_btn.pack(side="left", padx=4)
        
        self.export_btn = ttk.Button(control_frame, text="💾 导出报告", command=self.export_report)
        self.export_btn.pack(side="left", padx=4)
        
        ttk.Button(control_frame, text="🗑 清空显示", command=self.clear_output).pack(side="left", padx=4)

        status = ttk.Label(wrapper, textvariable=self.status_var, foreground="#1f4e79")
        status.pack(anchor="w", pady=(0, 10))

        self.text = tk.Text(wrapper, wrap="word", font=("Consolas", 11))
        self.text.pack(fill="both", expand=True)
        
        # 初始提示说明
        intro_text = (
            "欢迎使用！\n\n"
            "操作指南：\n"
            "1. 确认【输入配置】中的语料和人物名单文件路径正确（可以自己浏览替换）。\n"
            "   - 如果你之前已经保存过训练好的模型，也可以在【已有模型】里选择它来跳过训练过程。\n"
            "2. 在下拉框选择需要分析的核心人物。\n"
            "3. 点击【▶ 运行分析】按钮。\n"
            "4. 分析完成后，可以点击上方按钮查看图表，或者把模型保存到磁盘。\n"
        )
        self.text.insert("1.0", intro_text)

    def browse_file(self, var: tk.StringVar, filetypes=None, is_char=False):
        if filetypes is None:
            filetypes = [("Text Files", "*.txt"), ("All Files", "*.*")]
        path = filedialog.askopenfilename(filetypes=filetypes)
        if path:
            var.set(path)
            if is_char:
                self.update_character_dropdown()
                
    def update_character_dropdown(self):
        path = Path(self.char_path_var.get())
        if path.exists():
            chars = load_characters(path)
            self.char_combo['values'] = chars
            if chars and self.target_var.get() not in chars:
                self.target_var.set(chars[0])

    def set_output(self, report: str):
        self.text.delete("1.0", tk.END)
        self.text.insert(tk.END, report)

    def run_analysis_async(self):
        target = self.target_var.get().strip()
        corpus_p = Path(self.corpus_path_var.get().strip())
        char_p = Path(self.char_path_var.get().strip())
        model_p = Path(self.model_path_var.get().strip()) if self.model_path_var.get().strip() else None
        
        if not target:
            messagebox.showwarning("提示", "请先选择或输入一个分析目标。")
            return
            
        if not corpus_p.exists() and not model_p:
            messagebox.showerror("错误", "指定的小说文本文件不存在！")
            return
            
        if not char_p.exists():
            messagebox.showerror("错误", "指定的人物名单文件不存在！")
            return
            
        if not jieba or not Word2Vec:
            messagebox.showerror("环境错误", "缺少 `jieba` 或 `gensim` 库。\n\n请在终端执行:\npip install -r requirements.txt")
            return
            
        # 禁用按钮，避免重复点击
        self.run_btn.config(state="disabled")
        self.export_btn.config(state="disabled")
        self.bar_btn.config(state="disabled")
        self.net_btn.config(state="disabled")
        self.save_model_btn.config(state="disabled")
        
        msg = "⏳ 正在读取本地模型，请稍候..." if model_p else "⏳ 正在读取语料并训练 Word2Vec 模型，请稍候..."
        self.status_var.set(msg)
        self.set_output("处理中...\n这可能需要几秒钟，具体取决于语料大小和计算机性能。")
        
        # 开启子线程执行模型训练，避免阻塞 UI 刷新
        threading.Thread(target=self._run_analysis_task, args=(target, corpus_p, char_p, model_p, self.pairs_var.get()), daemon=True).start()

    def _run_analysis_task(self, target: str, corpus_p: Path, char_p: Path, model_p: Path, pairs_str: str):
        try:
            custom_pairs = parse_custom_pairs(pairs_str) if pairs_str else None
            result = build_result(target, corpus_p, char_p, model_p, custom_pairs)
            report = format_report(result)
            save_outputs(result, report)
            
            # 使用 after 方法安全地切回主线程更新 UI
            self.root.after(0, self._on_analysis_success, result, report)
        except Exception as exc:
            self.root.after(0, self._on_analysis_fail, exc)

    def _on_analysis_success(self, result, report):
        self.current_result = result
        self.set_output(report)
        self.status_var.set("✅ 分析完成！报告已保存至 outputs/last_run_report.txt。")
        self.run_btn.config(state="normal")
        self.export_btn.config(state="normal")
        self.save_model_btn.config(state="normal")
        if plt:
            self.bar_btn.config(state="normal")
            self.net_btn.config(state="normal")

    def _on_analysis_fail(self, exc):
        self.status_var.set("❌ 分析失败。")
        self.set_output(f"运行过程中发生错误：\n{exc}")
        self.run_btn.config(state="normal")
        self.export_btn.config(state="normal")
        messagebox.showerror("运行错误", f"分析过程中发生错误：\n{exc}")
        
    def save_model(self):
        if not self.current_result or "model" not in self.current_result:
            return
            
        file_path = filedialog.asksaveasfilename(
            title="保存 Word2Vec 模型",
            defaultextension=".model",
            filetypes=[("Model Files", "*.model"), ("All Files", "*.*")],
            initialfile="gensim_novel.model",
        )
        if not file_path:
            return
            
        try:
            self.current_result["model"].save(file_path)
            self.status_var.set(f"✅ 模型已成功保存到: {file_path}")
            messagebox.showinfo("成功", f"模型已持久化保存至：\n{file_path}\n下次可以直接在“已有模型”处加载它。")
        except Exception as e:
            messagebox.showerror("保存失败", f"保存模型时出错：\n{e}")
        
    def show_bar_chart(self):
        if self.current_result:
            plot_similarity_bar(self.current_result)
            
    def show_network_chart(self):
        if self.current_result:
            plot_network_graph(self.current_result)

    def export_report(self):
        content = self.text.get("1.0", tk.END).strip()
        if not content or "欢迎使用" in content or "训练中" in content:
            messagebox.showwarning("提示", "当前没有可导出的分析结果。")
            return
            
        file_path = filedialog.asksaveasfilename(
            title="导出分析报告",
            defaultextension=".txt",
            filetypes=[("文本文件", "*.txt"), ("所有文件", "*.*")],
            initialfile=f"gensim_report_{self.target_var.get()}.txt",
        )
        if not file_path:
            return
            
        Path(file_path).write_text(content, encoding="utf-8")
        self.status_var.set(f"✅ 报告已导出到: {file_path}")

    def clear_output(self):
        self.text.delete("1.0", tk.END)
        self.status_var.set("显示区域已清空。")


def run_cli_demo():
    target = "唐僧"
    if not jieba or not Word2Vec:
        print("错误：缺少 `jieba` 或 `gensim`，无法运行。")
        print("请先执行: pip install -r requirements.txt")
        return
        
    print("正在进行真实模型训练，请稍候...")
    try:
        result = build_result(target, CORPUS_PATH, CHARACTERS_PATH)
        report = format_report(result)
        save_outputs(result, report)
        print("\n" + report)
        print("\n分析完成，结果已保存到 outputs 目录。")
    except Exception as e:
        print(f"\n分析失败: {e}")


def parse_args():
    parser = argparse.ArgumentParser(description="Gensim 人物关系分析工具")
    parser.add_argument("--cli", action="store_true", help="在命令行中运行，不启动 GUI")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.cli:
        run_cli_demo()
        return

    root = tk.Tk()
    app = AnalyzerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
