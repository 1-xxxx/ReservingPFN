# 迁移到 Mac Studio：私有 GitHub 仓库 + SSH

从 Phase 2 开始，计算放在 Mac Studio 上。流程分为四段：

- A. 在笔记本上把仓库推送到私有 GitHub；
- B. 在 Mac Studio 上做需要你本人操作的设置；
- C. 让笔记本可以免密 SSH 到 Mac Studio，这样 Claude 才能远程运行；
- D. Claude 通过 SSH 完成剩下的安装和验证。

全部完成、pytest 通过之后，才开始 Phase 2。

---

## A. 推送到私有 GitHub（在 Windows 笔记本上）

1. 在浏览器打开 https://github.com/new ，按下面填写：
   - Repository name 填 `ReservingPFN`；
   - 选 **Private**；
   - 不要勾选 README、.gitignore 或 license（仓库必须是空的）。
2. 推送前的检查已经做过：
   - 仓库只跟踪 50 个代码和报告文件；
   - CAS 原始 CSV、`data/processed/` 和 `runs/` 都在 `.gitignore` 里，不会上传；
   - 提交作者邮箱是 GitHub 的 noreply 地址。
3. 在 PowerShell 中执行（`1-xxxx` 是你的 GitHub 用户名）：

   ```powershell
   cd D:\ReservingPFN
   git remote add origin https://github.com/1-xxxx/ReservingPFN.git
   git push -u origin master
   ```

   第一次推送时，Git for Windows 自带的 Git Credential Manager 会弹出浏览器登录窗口。用你的 GitHub 账号授权一次即可，之后不再询问。

   也可以把空仓库建好后告诉我，由我执行这两条命令；弹出登录窗口时由你点授权。

## B. Mac Studio 上需要你本人操作的设置

在 Mac Studio 的“终端”中执行。

1. **打开远程登录（SSH）**：系统设置 → 通用 → 共享 → 打开“远程登录”。也可以用命令：

   ```bash
   sudo systemsetup -setremotelogin on
   ```

2. **记下用户名和地址**，发给我：

   ```bash
   whoami
   scutil --get LocalHostName      # 地址为 <这个名字>.local
   ipconfig getifaddr en0          # 有线网络的局域网 IP；无线可能是 en1
   ```

   如果 Mac Studio 和笔记本不在同一个局域网，请告诉我，需要另外的连接方式（例如 Tailscale）。

3. **防止睡眠**：系统设置 → 能耗 → 打开“显示器关闭时，防止自动进入睡眠”。长任务我还会用 `caffeinate` 再保护一层。

4. **安装命令行工具**（提供 git、编译器）：

   ```bash
   xcode-select --install
   ```

   会弹出图形安装窗口，点“安装”。

5. **让 Mac Studio 能读写这个私有仓库**（只授权这一个仓库）：

   ```bash
   ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_reservingpfn -N "" -C "macstudio-reservingpfn"
   printf 'Host github.com\n  IdentityFile ~/.ssh/id_ed25519_reservingpfn\n  IdentitiesOnly yes\n' >> ~/.ssh/config
   cat ~/.ssh/id_ed25519_reservingpfn.pub
   ```

   把最后一行输出的公钥复制下来，然后：
   - 打开 GitHub 仓库页面 → Settings → Deploy keys → Add deploy key；
   - 粘贴公钥，标题写 `macstudio`；
   - 勾选 **Allow write access**，Phase 2 起的提交要从 Mac 推回 GitHub。

   最后测试一次，第一次会询问是否信任 github.com，输入 `yes`：

   ```bash
   ssh -T git@github.com
   ```

## C. 让笔记本免密 SSH 到 Mac Studio（在 Windows 笔记本上）

Claude 在你的笔记本上运行，通过 `ssh macstudio ...` 远程执行命令，所以密钥要放在笔记本的当前用户下。

1. 生成密钥。提示输入口令时直接按两次回车（不设口令），否则 Claude 无法非交互地连接：

   ```powershell
   ssh-keygen -t ed25519 -f $env:USERPROFILE\.ssh\id_ed25519_macstudio
   ```

2. 把公钥装到 Mac Studio 上。把 `<用户名>` 和 `<名字>` 换成 B.2 中的结果，过程中需要输入一次 Mac 的登录密码：

   ```powershell
   Get-Content $env:USERPROFILE\.ssh\id_ed25519_macstudio.pub | ssh <用户名>@<名字>.local "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
   ```

3. 写入 SSH 配置。把 `<名字>` 和 `<用户名>` 替换掉后整段执行：

   ```powershell
   Add-Content -Encoding ascii $env:USERPROFILE\.ssh\config @"

   Host macstudio
       HostName <名字>.local
       User <用户名>
       IdentityFile ~/.ssh/id_ed25519_macstudio
       IdentitiesOnly yes
       ServerAliveInterval 60
   "@
   ```

   如果 `.local` 名字解析不到，把 `HostName` 改成 B.2 中的 IP。配置文件位于 `C:\Users\<你>\.ssh\config`，可以直接用文本编辑器修改。

4. 测试一次。第一次会询问是否信任这台主机，输入 `yes`；之后应该不再要密码：

   ```powershell
   ssh macstudio "uname -a"
   ```

完成后告诉我一声即可。

## D. Claude 通过 SSH 完成的部分（无需你操作）

1. 在 Mac 上安装 uv（`curl -LsSf https://astral.sh/uv/install.sh | sh`）和 Python 3.12（`uv python install 3.12`）。
2. `git clone git@github.com:1-xxxx/ReservingPFN.git ~/ReservingPFN`，并设置仓库内的 git 身份，与笔记本相同，使用 noreply 邮箱。
3. `uv sync`：按跨平台的 `uv.lock` 安装依赖；Mac 上的 torch 支持 MPS。
4. `uv run python scripts/download_schedule_p.py`：重新下载 CAS 原始数据，并用 `data/raw/SHA256SUMS.txt` 校验。
5. `uv run python scripts/run_phase0.py`：重建 `data/processed/`。
   - 冻结划分 `data/splits/company_split.csv` 如果与重算结果不一致，脚本会直接报错。
   - 脚本会重写 `reports/phase0_*`，之后用 `git status` 确认这些已提交的报告**没有任何变化**，以此证明 Mac 上的 Phase 0 数据与笔记本完全一致。
6. `uv run pytest`：应为 80 项全部通过。
7. 确认 `select_device("auto")` 返回 `mps`，并在 MPS 上做一次 float32 小张量运算。
8. 长任务的运行方式：`nohup caffeinate -dims uv run python ... > run.log 2>&1 &`，断开 SSH 不会中断，也不会睡眠。

全部通过后，我会汇报结果，然后开始 Phase 2 合成数据生成器（SCM / Actuarial Prior）的设计。
