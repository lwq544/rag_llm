for i, config in enumerate(metrics_config):
    plt.figure(figsize=(10, 6))

    # 绘制柱状图
    ax = sns.barplot(
        data=df,
        x="Category",
        y=config["column"],
        hue="Model",
        palette=palette,
        edgecolor="black",
        linewidth=0.8,
        errorbar=None
    )

    # 【修复点 1】：增大 pad 值，让标题和图表保持一点呼吸感
    plt.title(config["title"], fontsize=16, fontweight='bold', pad=20)

    # 动态 Y 轴上限计算，留出 35% 的顶部空间给图例
    max_val = df[config["column"]].max()
    plt.ylim(0, max(0.5, max_val * 1.35))

    plt.ylabel(config["ylabel"], fontweight='bold')
    plt.xlabel("")

    # 【修复点 2】：去掉 bbox_to_anchor，直接利用 loc='upper center' 将图例放入图表内部上方留白处
    plt.legend(title="", loc='upper center', ncol=3, frameon=False)

    # 添加柱子上的精确数值标签
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', padding=3, fontsize=11)

    # 坐标轴与网格线净化
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', linestyle='--', alpha=0.6)

    plt.tight_layout()

    # 双格式保存
    save_path_png = os.path.join(output_dir, f"chart_{i + 1}_{config['column'].lower()}.png")
    save_path_pdf = os.path.join(output_dir, f"chart_{i + 1}_{config['column'].lower()}.pdf")

    plt.savefig(save_path_png, dpi=300, bbox_inches='tight')
    plt.savefig(save_path_pdf, format='pdf', bbox_inches='tight')
    plt.close()