# ICASSP 2027 投稿稿（CacheFormer）

## 文件

| 文件 | 用途 |
|------|------|
| `cacheformer_icassp.tex` | **正式投稿英文稿**（目标 4+1 页） |
| `cacheformer_icassp_zh.tex` | 中文对照检查稿（结构相同，勿投稿） |
| `refs.bib` | 参考文献 |
| `spconf.sty` / `IEEEbib.bst` | 官方 Paper Kit 样式（已下载） |
| `figures/` | 可选外置图；当前总览图为 TikZ，可不依赖 PNG |

## 编译

英文（投稿）：

```bash
pdflatex cacheformer_icassp
bibtex cacheformer_icassp
pdflatex cacheformer_icassp
pdflatex cacheformer_icassp
```

中文检查稿：

```bash
xelatex cacheformer_icassp_zh
bibtex cacheformer_icassp_zh
xelatex cacheformer_icassp_zh
xelatex cacheformer_icassp_zh
```

Overleaf：英文选 **pdfLaTeX**；中文选 **XeLaTeX**。

## 投稿前必改

1. 替换 `\name` / `\address` / 通讯邮箱占位符  
2. 每位作者注册并在 CMS 填写 **ORCID**（见下方）  
3. 确认 PDF ≤4 页正文 + 可选第 5 页仅参考文献/致谢/伦理  
4. 去掉页码；作者名单与 CMS 表单完全一致  
5. 建议 EDICS：`MM-SYN-REND` 等（见会议 Paper Topics）

官方入口：

- Paper Kit: https://cmsworkshops.com/ICASSP2027/papers/paper_kit.php  
- 截稿：2026-09-16  

## ORCID 注册步骤

ICASSP 2027 要求**每位作者**提供有效 ORCID，否则无法完成投稿。

1. 打开 https://orcid.org/register  
2. 填写姓名、邮箱，设置密码；用邮箱验证链接激活账号  
3. 登录后在个人主页顶部可见形如 `https://orcid.org/0000-0002-XXXX-XXXX` 的 ID  
4. （推荐）在 **Employment / Education** 补全单位，提高可信度  
5. 在 ICASSP CMS 提交论文时，为每位作者粘贴对应 ORCID  
6. 若已有 ORCID：https://orcid.org/signin 登录即可，勿重复注册  

注意：ORCID 免费；一人一个号；合作者各自注册后把 ID 发给通讯作者填写。
