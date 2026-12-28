from misc.misc import getModule
import os


class MarsConfigFactory(object):
    @staticmethod
    def loadConfig(cfgname, mode, root, nobuf):
        module, baseName, tags = getModule("cfgops", cfgname)
        mcfg = module.mcfg(tags)
        mcfg.mode = mode
        mcfg.root = os.path.abspath(root)
        mcfg.cfgname = cfgname
        mcfg.nobuf = nobuf
        return mcfg.finalize(tags)
