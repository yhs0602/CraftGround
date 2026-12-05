---
title: Installation
nav_order: 2
---

# **Installation Guide**  

CraftGround requires CMake 3.28 or newer to build its native code. Install a compatible version with Conda or pip if needed.

---

## **Linux / macOS Installation**  

```bash
conda create -n exp_craftground python=3.11
conda activate exp_craftground
conda install -c conda-forge openjdk=21 cmake glew libpng zlib opengl flite
pip install craftground
```

Install an extra to add a Minecraft runtime. The base package installs Minecraft 1.21.

| Minecraft | Install CraftGround 2.9.2 | JVM used by the runtime |
| --- | --- | --- |
| 1.21 | `pip install 'craftground==2.9.2'` | JDK 21 |
| 1.11.2 | `pip install 'craftground[mc1112]==2.9.2'` | JDK 21 |
| 1.16.5 | `pip install 'craftground[mc1165]==2.9.2'` | JDK 21 |
| 26.2 | `pip install 'craftground[mc262]==2.9.2'` | JDK 25 |
| 26.3 | `pip install 'craftground[mc263]==2.9.2'` | JDK 25 |

Select your runtime with `craftground.make(mc_version="26.3")` or the installed Minecraft version. The 26.2 and 26.3 Gradle builds can download JDK 25 when it is missing. [Game audio observations](../observation_space/index.md#audiowaveform)

---

## **Windows Installation**  

### **1. Enable Long File Paths (Windows Limitation Fix)**  

> 🛑 Windows has a **default path length limitation** (~260 characters).  
> You may need to enable **long file paths** to avoid issues during installation.  

#### **Option 1: Edit Registry (Manual Method)**  
1. Open `regedit` (`Windows + R`, type `regedit`, and press **Enter**).  
2. Navigate to:  
   ```
   HKEY_LOCAL_MACHINE\SYSTEM\CurrentControlSet\Control\FileSystem
   ```
3. Find `LongPathsEnabled` and **set its value to `1`**.  
4. Restart your PC to apply changes.  

#### **Option 2: Run This Command (Automated Method)**  
Alternatively, run this command in **Command Prompt (Admin mode):**  
```cmd
reg add "HKLM\SYSTEM\CurrentControlSet\Control\FileSystem" /v LongPathsEnabled /t REG_DWORD /d 1 /f
```

---

### **2. Install CraftGround on Windows**  

Once long file paths are enabled, proceed with installation:  

```powershell
conda create -n exp_craftground python=3.11
conda activate exp_craftground
conda install -c conda-forge openjdk=21 cmake glew libpng zlib opengl flite
pip install craftground
```

This will:  
✅ **Create a new Conda environment**  
✅ **Install required dependencies**  
✅ **Ensure the latest version of CMake is used**  
✅ **Install CraftGround**  

---

## **Troubleshooting**  

### **CMake Not Found or Outdated Version**  
If you encounter issues where `cmake` is missing or an outdated version is detected:  

#### **Check Installed CMake Version**  
```bash
cmake --version
```
> `cmake` should report version 3.28.0 or later.

#### **Manually Install Latest CMake** (If Needed)  
```bash
pip install --upgrade cmake
```

---

## **Next Steps**  

🎯 **You're all set!**  
Now, you can proceed to:  
- [Run Your First Experiment](../configuration/index)  
- [Learn About Observation](../observation_space/index) & [Action Spaces](../action_space)
