# MergeProof

检查 LoRA 合并后的文件是否满足你声明的权重更新关系，而不只是确认合并命令执行成功。

```sh
python -m pip install .
mergeproof demo --output demo
```

打开 `demo/good.html` 与 `demo/bad.html`。坏样例真的把更新系数加倍，由检查器读取文件后定位错误，不是预写结论。输出目录须不存在。

当前版本只支持单文件 safetensors、FP32、标准非量化 Linear LoRA。verify 需要显式提供 base/A/B 对应键与 alpha；也可以从 PEFT 配置和张量清单生成同一份显式清单。工具不执行模型，不需要 GPU 或 API key。CLI、清单格式与误差公式见[英文文档](README.md)。

### 从 PEFT 生成清单

```sh
mergeproof manifest --config adapter_config.json \
  --base base.safetensors --adapter adapter.safetensors \
  --output manifest.json
```

`--base` 与 `--adapter` 可接受 safetensors 文件，也可接受 JSON 张量清单：清单是张量名到 `{"dtype":"F32","shape":[6,8]}` 描述的对象，`data_offsets` 可省略。也可显式使用 `--base-inventory` 与 `--adapter-inventory`。输出采用原子发布；默认拒绝覆盖已有文件，确认替换才添加 `--force`。

生成器只支持标准非量化 Linear LoRA。`target_modules` 与 rank/alpha 模式的键按字面模块后缀匹配；正则目标、DoRA、rsLoRA、偏置或 LoRA 偏置更新、修改基座初始化以及额外适配器张量都会拒绝。`fan_in_fan_out=true` 的转置权重存储（包括 PEFT `Conv1D` 适配器）不受支持，命令返回 `UNSUPPORTED`，不会把 `[in,out]` 权重误作普通 `[out,in]` Linear 权重。每个被选中的 base `.weight` 张量都必须对应一对完整 A/B；缺失已选目标会报错，未选中的 base 张量则允许存在。每个 A 张量的实际形状必须与配置 rank 一致；目标或模式出现歧义时直接报错，不猜测。生成文件使用上面的 schema，可直接交给 `verify`。

`verify --json ... --html ...` 的输出路径默认必须不存在。任一目标已存在时，命令返回结构化 `ERROR`，且不改动任何报告；确认替换请添加 `--force`。JSON 与 HTML 会先完整写入临时文件，再一起发布。使用 `--force` 替换时，原文件先备份；后续发布失败会按相反顺序恢复。回滚前会核对已发布文件的身份：并发替换的文件会被保留，不会被删除或覆盖，旧报告备份会保留并在结构化错误中列出。若恢复也失败，错误中的 `recovery` 列表会给出保留的备份文件名。这是尽力而为的异常处理，不具备崩溃原子性：进程终止、断电、中断和未协作写入者不会被完整串行化，并发读取者可能观察到两次文件发布之间的中间状态。

判定采用向外舍入的区间包络；区间无法判定的元素用精确有理数（Fraction）按固定行序复核，共享 `--max-exact-terms` 预算（默认 100000 项，0 关闭）。精确预算耗尽报 INDETERMINATE，绝不报 PASS。补偿求和只作为诊断残差展示，不参与判定。

总工作量也有独立上限：`--max-total-bytes`（默认 8 GiB）、`--max-total-elements`（2^31）、`--max-total-read-bytes`（24 GiB）、`--max-seconds`（3600）。整数范围为 `[1, 2^63-1]`，秒数须为 `(0, 86400]` 内的有限数。四个输入（含清单）先 stat 再哈希；稀疏文件按表观大小拒绝，不会按逻辑大小分配。所有文件的张量元素数在读取张量前累计，跨文件逻辑共享也重复计数。读取记账覆盖快照复制、稳定性重哈希、清单/头/张量/原始比较及最终哈希的实际描述符字节；预定量只作为估算记录，不再重复计入预算，也不包含操作系统预读或页缓存。分块与瓦片之间及最终状态前检查时间。任何总预算耗尽都返回 ERROR 和 `total_budget` 发现，绝不 PASS；配置与逻辑读取量写入报告。

所有输入先通过打开的文件句柄复制到私有临时目录，再解析和验证。同一设备/inode 的源文件只捕获一次，base/merged 等别名共享同一不可变快照。复制时核对设备/inode/大小/mtime/ctime（可用时）及源文件稳定性重哈希；后续清单、头、张量、原始比较和最终哈希全部通过保留的描述符读取，最终状态前再次校验身份和字节，所有退出路径都清理临时目录。这隔离普通路径替换与修改后还原竞态，但需要与输入总大小相等的临时磁盘空间，不能防御有权修改进程内存或文件描述符的特权主机。

数值策略比较更新量，而不是按巨大 base 权重放宽容差。默认容差不保证适合所有真实合并后端；请结合误差证据判断，不要为了通过而盲目调大。若原始 base 本身也能通过，报告 INDETERMINATE，而不是证明合并发生过。

PEFT 路径已在 CPU 上以 PEFT 0.19.1 / torch 2.12.0 实测 rank 1、4、8：使用生成清单验证真实合并 PASS，alpha 加倍 FAIL，目标交换 FAIL，未合并的 base FAIL。其他版本与后端未验证。

退出码：PASS 0、FAIL 1、ERROR 2、INDETERMINATE 3、UNSUPPORTED 4。未知变体、低精度与不完整输入不会默认为通过。

这不是模型质量评测、训练来源证明或后门检测工具。目前尚无真实用户采用数据；MIT 许可，AI 辅助实现。提交问题时请使用自制小样例，不上传私有权重。

## 快速开始与支持状态

### 问题
验证本地 LoRA 合并是否把声明的更新应用到正确张量，并且未改变非目标字节。

### 安装
```sh
python -m pip install .
```

### 成功命令
```sh
mergeproof demo --output demo
```
预期：生成的正确对照通过，演示写出可检查的 HTML/JSON 证据；退出码 0。

### 故意失败命令
```sh
mergeproof verify --base demo/base.safetensors --adapter demo/adapter.safetensors --merged demo/bad.safetensors --manifest demo/manifest.json
```
预期：故意加倍的更新被报告为 FAIL；退出码 1。

### 证据与覆盖边界
证据包括从真实与 JSON 张量清单生成清单、字面目标/rank/alpha 模式、歧义与不支持变体拒绝、手算矩阵、错误缩放、同形状层交换、缺失/未使用键、非目标变更、非有限值、分块不变性、零更新歧义、精确抵消/减法、总字节/元素/读取/时间预算、描述符不可变快照、畸形元数据拒绝、归档安全与源字节契约、仓库外安装包来源验证，以及 rank 1/4/8 的真实 PEFT 合并与错误 alpha/目标交换对照。覆盖范围是显式 FP32 标准 Linear LoRA 方程，不是模型行为或形式化验证。

### 支持状态
版本 0.2.2 支持 Python 3.10+、单文件 FP32 safetensors 和标准非量化 Linear LoRA。文档路径是源码检出。维护为尽力而为，不提供 SLA。

### 限制
不支持分片索引、FP16/BF16、DoRA、rsLoRA、量化、偏置更新、额外模块、正则目标选择和修改后的基座语义。清单生成可读取 JSON 清单，但 verify 仍要求三个单文件 FP32 safetensors。哈希标识字节但不认证来源；描述符快照可隔离普通路径替换与同用户路径替换，但不能防御修改进程内存或文件描述符的特权主机，且临时磁盘成本等于输入大小；总预算不限制进程 RSS。
