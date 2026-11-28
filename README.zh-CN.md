# MergeProof

检查 LoRA 合并后的文件是否满足你声明的权重更新关系，而不只是确认合并命令执行成功。

```sh
python -m pip install .
mergeproof demo --output demo
```

打开 `demo/good.html` 与 `demo/bad.html`。坏样例真的把更新系数加倍，由检查器读取文件后定位错误，不是预写结论。输出目录须不存在。

当前版本只支持单文件 safetensors、FP32、标准非量化 Linear LoRA。需要显式提供 base/A/B 对应键与 alpha；不自动猜层名，不执行模型，不需要 GPU 或 API key。CLI、清单格式与误差公式见[英文文档](README.md)。

判定采用向外舍入的区间包络；区间无法判定的元素用精确有理数（Fraction）按固定行序复核，共享 `--max-exact-terms` 预算（默认 100000 项，0 关闭）。精确预算耗尽报 INDETERMINATE，绝不报 PASS。补偿求和只作为诊断残差展示，不参与判定。

总工作量也有独立上限：`--max-total-bytes`（默认 8 GiB）、`--max-total-elements`（2^31）、`--max-total-read-bytes`（24 GiB）、`--max-seconds`（3600）。整数范围为 `[1, 2^63-1]`，秒数须为 `(0, 86400]` 内的有限数。四个输入（含清单）先 stat 再哈希；稀疏文件按表观大小拒绝，不会按逻辑大小分配。所有文件的张量元素数在读取张量前累计，跨文件逻辑共享也重复计数。读取记账覆盖快照复制、稳定性重哈希、清单/头/快照校验、保守预定的张量面板和原始比较，不包含操作系统预读或页缓存。分块与瓦片之间及最终状态前检查时间。任何总预算耗尽都返回 ERROR 和 `total_budget` 发现，绝不 PASS；配置与逻辑读取量写入报告。

所有输入先通过打开的文件句柄复制到私有临时目录，再解析和验证。复制时有界哈希源文件与快照，并核对设备/inode/大小/mtime/ctime（可用时）及源文件稳定性重哈希；后续只读快照，最终状态前再次校验身份和字节，所有退出路径都清理临时目录。这隔离普通路径替换与修改后还原竞态，但需要与输入总大小相等的临时磁盘空间，不能防御有权修改私有临时文件的主机。

数值策略比较更新量，而不是按巨大 base 权重放宽容差。默认容差不保证适合所有真实合并后端；请结合误差证据判断，不要为了通过而盲目调大。若原始 base 本身也能通过，报告 INDETERMINATE，而不是证明合并发生过。

PEFT 路径已在 CPU 上以 PEFT 0.19.1 / torch 2.12.0 实测 rank 1、4、8：真实合并 PASS，alpha 加倍 FAIL，未合并的 base FAIL。其他版本与后端未验证。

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
证据包括手算矩阵、错误缩放、同形状层交换、缺失/未使用键、非目标变更、非有限值、分块不变性、零更新歧义、总字节/元素/读取/时间预算、真实路径替换与修改后还原竞态、快照损坏/清理、CLI 输出、归档安全与源字节契约、安装后导入/演示，以及 rank 1/4/8 的真实 PEFT 合并。覆盖范围是显式 FP32 标准 Linear LoRA 方程，不是模型行为或形式化验证。

### 支持状态
版本 0.2.0 支持 Python 3.10+、单文件 FP32 safetensors 和标准非量化 Linear LoRA。文档路径是源码检出。维护为尽力而为，不提供 SLA。

### 限制
不支持分片索引、FP16/BF16、DoRA、rsLoRA、量化、偏置更新、额外模块和修改后的基座语义。哈希标识字节但不认证来源；快照隔离不能防御特权主机，且临时磁盘成本等于输入大小；总预算不限制进程 RSS。
