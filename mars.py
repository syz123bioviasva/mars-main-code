import sys
import os
from engine.engine import MarsEngine


if __name__ == "__main__":
    mode = "pipe"
    nobuf = False
    #cfgname = "c1.nano.full"  # 移除蒸馏配置
    #cfgname = "c1.nano.teacher"
    cfgname = "c1.nano.distillation"

    for i in range(len(sys.argv)):
        arg = sys.argv[i]
        if arg == "-nobuf":
            nobuf = True
        elif arg == "-train":
            mode = "train"
        elif arg == "-eval":
            mode = "eval"
        elif arg == "-pipe":
            mode = "pipe"

    # 创建引擎实例
    engine = MarsEngine(
        mode=mode,
        cfgname=cfgname,
        root="marsdata",  # 数据和权重文件的根目录
        nobuf=nobuf,
    )
    
    # 运行
    engine.run()
