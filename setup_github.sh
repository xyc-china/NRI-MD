#!/bin/bash

# NRI-MD GitHub 设置脚本
# 此脚本帮助您将更新后的NRI-MD项目上传到您的GitHub仓库

echo "=========================================="
echo "NRI-MD GitHub 仓库设置脚本"
echo "=========================================="

# 检查是否有GITHUB_TOKEN
if [ -z "$GITHUB_TOKEN" ]; then
    echo "警告: 未检测到GITHUB_TOKEN环境变量"
    echo "请确保您已设置GitHub Personal Access Token"
    echo ""
fi

echo "当前git状态:"
git status --short

echo ""
echo "选择操作方式:"
echo "1. 推送到现有的fork仓库"
echo "2. 创建新的GitHub仓库"
echo "3. 仅显示推送命令（手动执行）"
echo ""

read -p "请选择 (1-3): " choice

case $choice in
    1)
        echo ""
        read -p "请输入您的GitHub用户名: " username
        read -p "请输入仓库名称 (默认: NRI-MD): " repo_name
        repo_name=${repo_name:-NRI-MD}
        
        echo "设置远程仓库..."
        git remote set-url origin https://github.com/$username/$repo_name.git
        
        echo "推送到您的仓库..."
        git push -u origin python310-modernization
        
        echo "✅ 完成！您的更新已推送到: https://github.com/$username/$repo_name"
        echo "分支: python310-modernization"
        ;;
        
    2)
        echo ""
        read -p "请输入您的GitHub用户名: " username
        read -p "请输入新仓库名称 (默认: NRI-MD-Python310): " repo_name
        repo_name=${repo_name:-NRI-MD-Python310}
        
        if [ -n "$GITHUB_TOKEN" ]; then
            echo "创建新的GitHub仓库..."
            curl -H "Authorization: token $GITHUB_TOKEN" \
                 -H "Accept: application/vnd.github.v3+json" \
                 https://api.github.com/user/repos \
                 -d "{\"name\":\"$repo_name\",\"description\":\"Neural Relational Inference for Molecular Dynamics - Python 3.10+ Compatible Version\",\"private\":false}"
            
            echo ""
            echo "设置远程仓库..."
            git remote set-url origin https://github.com/$username/$repo_name.git
            
            echo "推送到新仓库..."
            git push -u origin python310-modernization
            
            echo "✅ 完成！新仓库已创建: https://github.com/$username/$repo_name"
        else
            echo "请先在GitHub上手动创建仓库: $repo_name"
            echo "然后运行以下命令:"
            echo ""
            echo "git remote set-url origin https://github.com/$username/$repo_name.git"
            echo "git push -u origin python310-modernization"
        fi
        ;;
        
    3)
        echo ""
        echo "手动推送命令:"
        echo "==============="
        echo ""
        echo "# 1. 在GitHub上创建新仓库或fork原仓库"
        echo ""
        echo "# 2. 设置远程仓库 (替换YOUR_USERNAME和REPO_NAME)"
        echo "git remote set-url origin https://github.com/YOUR_USERNAME/REPO_NAME.git"
        echo ""
        echo "# 3. 推送更新"
        echo "git push -u origin python310-modernization"
        echo ""
        echo "# 4. (可选) 推送到main分支"
        echo "git checkout main"
        echo "git merge python310-modernization"
        echo "git push origin main"
        echo ""
        echo "# 5. (可选) 创建Pull Request"
        echo "# 在GitHub网页界面创建从python310-modernization到main的PR"
        ;;
        
    *)
        echo "无效选择"
        exit 1
        ;;
esac

echo ""
echo "=========================================="
echo "项目信息:"
echo "- Python版本: 3.10+"
echo "- PyTorch版本: 2.0+"
echo "- 新增文件: $(git diff --name-only HEAD~1 | wc -l) 个"
echo "- 分支: python310-modernization"
echo "=========================================="
echo ""
echo "下一步建议:"
echo "1. 在GitHub上查看您的仓库"
echo "2. 更新README.md中的仓库链接"
echo "3. 创建Release标签"
echo "4. 设置GitHub Actions (可选)"
echo "5. 邀请协作者 (可选)"