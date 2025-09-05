#!/bin/bash

# 快速上传脚本 - NRI-MD Python 3.10+ 版本

echo "🚀 NRI-MD Python 3.10+ 版本上传脚本"
echo "======================================"

# 检查当前状态
echo "📋 当前git状态:"
git status --short

echo ""
echo "📦 准备上传的新文件:"
echo "- pyproject.toml (现代Python项目配置)"
echo "- requirements.txt (依赖管理)"
echo "- nri_md/ (重构的包结构)"
echo "- tests/ (测试套件)"
echo "- demo.py (演示脚本)"
echo "- PYTHON310_MIGRATION.md (迁移指南)"
echo "- 以及其他现代化文件..."

echo ""
echo "🔧 请先在GitHub上创建新仓库："
echo "1. 访问 https://github.com/new"
echo "2. 仓库名称：NRI-MD-Python310 (或您喜欢的名称)"
echo "3. 描述：Neural Relational Inference for Molecular Dynamics - Python 3.10+ Compatible"
echo "4. 选择 Public"
echo "5. 不要初始化README (我们已经有了)"
echo "6. 点击 Create repository"

echo ""
read -p "✅ 已创建GitHub仓库？请输入您的GitHub用户名: " username
read -p "📝 请输入仓库名称 (默认: NRI-MD-Python310): " repo_name
repo_name=${repo_name:-NRI-MD-Python310}

echo ""
echo "🔗 设置远程仓库..."
git remote set-url origin https://github.com/$username/$repo_name.git

echo "📤 推送python310-modernization分支..."
git push -u origin python310-modernization

echo "🔄 切换到main分支并合并..."
git checkout main
git merge python310-modernization --no-edit

echo "📤 推送main分支..."
git push origin main

echo ""
echo "🎉 上传完成！"
echo "======================================"
echo "📍 您的仓库地址: https://github.com/$username/$repo_name"
echo "🌟 主要分支: main"
echo "🔧 开发分支: python310-modernization"
echo ""
echo "📋 下一步建议:"
echo "1. 访问您的仓库查看文件"
echo "2. 创建Release标签: git tag v1.0.0 && git push origin v1.0.0"
echo "3. 在GitHub上创建Release页面"
echo "4. 更新仓库描述和主题标签"
echo "5. 启用Issues和Discussions (可选)"
echo ""
echo "🧪 测试安装:"
echo "pip install git+https://github.com/$username/$repo_name.git"