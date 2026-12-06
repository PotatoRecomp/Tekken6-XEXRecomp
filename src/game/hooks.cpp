// Hooks for default.xex. A strong definition replaces the recompiled function at that address, for example:
//
// #include "xdk/hle.h"
//
// PPC_EXTERN_FUNC(__imp__sub_82012345);
// PPC_FUNC(sub_82012345) {
//     __imp__sub_82012345(ctx, base);  // the original
// }
//
// None yet. Movies (XMedia2 XMV player, 82341C88) play as they are: the WMV decoder runs on the CPU and copies its
// Y/U/V planes into the game's own linear textures, which the game draws itself.
