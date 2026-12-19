"""Run the stdin replay oracle under Balatro's Mac Lua framework, without LOVE."""

import ctypes as c
import os
from pathlib import Path

app = (
    Path.home()
    / "Library/Application Support/Steam/steamapps/common/Balatro/Balatro.app"
)
lib = c.CDLL(str(app / "Contents/Frameworks/Lua.framework/Versions/A/Lua"))
lib.luaL_newstate.restype = c.c_void_p
lib.lua_tolstring.restype = c.c_char_p
state = c.c_void_p(lib.luaL_newstate())
if not state:
    raise MemoryError("Lua state")
os.chdir(Path(__file__).parent)
lib.luaL_openlibs(state)
try:
    code = b"""jit.off(); arg={[0]='replay_actions.lua',[1]='-'}
    debug.sethook(function() if os.clock()>60 then error('oracle timeout') end end,'',100000)
    dofile(arg[0])"""
    if lib.luaL_loadstring(state, code) or lib.lua_pcall(state, 0, 0, 0):
        raise RuntimeError(lib.lua_tolstring(state, -1, None))
finally:
    lib.lua_close(state)
