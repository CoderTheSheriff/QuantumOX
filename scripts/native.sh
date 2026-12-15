#!/bin/sh

# Detect host capabilities and select the best matching artifact filename.

all_flags_present() {
  for wanted_flag in "$@"; do
    printf '%s\n' "$cpu_flags" | grep -q -w "$wanted_flag" || return 1
  done
}

load_cpu_flags() {
  cpu_flags=$(awk '
    /^flags[ \t]*:|^Features[ \t]*:/ {
      gsub(/^flags[ \t]*:[ \t]*|^Features[ \t]*:[ \t]*|[_.]/, "")
      line=$0
    }
    END { print line }
  ' /proc/cpuinfo)
}

is_znver1_or_2() {
  cpu_vendor=$(awk '/^vendor_id/{print $3; exit}' /proc/cpuinfo)
  cpu_family=$(awk '/^cpu family/{print $4; exit}' /proc/cpuinfo)
  [ "$cpu_vendor" = "AuthenticAMD" ] && [ "$cpu_family" = "23" ] && amd_znver_1_2=true
}

detect_loongarch64() {
  if all_flags_present lasx; then
    target_arch='loongarch64-lasx'
  elif all_flags_present lsx; then
    target_arch='loongarch64-lsx'
  else
    target_arch='loongarch64'
  fi
}

detect_x86_64() {
  if all_flags_present avx512f avx512cd avx512vl avx512dq avx512bw avx512ifma \
      avx512vbmi avx512vbmi2 avx512vpopcntdq avx512bitalg avx512vnni \
      vpclmulqdq gfni vaes; then
    target_arch='x86-64-avx512icl'
  elif all_flags_present avx512vnni avx512dq avx512f avx512bw avx512vl; then
    target_arch='x86-64-vnni512'
  elif all_flags_present avx512f avx512bw; then
    target_arch='x86-64-avx512'
  elif all_flags_present avxvnni; then
    target_arch='x86-64-avxvnni'
  elif [ -z "${amd_znver_1_2+1}" ] && all_flags_present bmi2; then
    target_arch='x86-64-bmi2'
  elif all_flags_present avx2; then
    target_arch='x86-64-avx2'
  elif all_flags_present sse41 && all_flags_present popcnt; then
    target_arch='x86-64-sse41-popcnt'
  else
    target_arch='x86-64'
  fi
}

detect_ppc64() {
  if grep -q -w "altivec" /proc/cpuinfo; then
    power_level=$(grep -oP -m 1 'cpu\t+: POWER\K\d+' /proc/cpuinfo)
    if [ "0$power_level" -gt 7 ]; then
      # VSX is available starting with POWER8
      target_arch='ppc-64-vsx'
    else
      target_arch='ppc-64-altivec'
    fi
  else
    target_arch='ppc-64'
  fi
}

os_kernel=$(uname -s)
machine_arch=$(uname -m)

case $os_kernel in
  Darwin)
    case $machine_arch in
      arm64)
        target_arch='apple-silicon'
        artifact_arch='m1-apple-silicon'
        ;;
      x86_64)
        cpu_flags=$(sysctl -n machdep.cpu.features machdep.cpu.leaf7_features \
          | tr '\n' ' ' \
          | tr '[:upper:]' '[:lower:]' \
          | tr -d '_.')
        detect_x86_64
        if [ "$target_arch" = 'x86-64-avx512' ]; then
          artifact_arch='x86-64-bmi2'
        fi
        ;;
    esac
    artifact_os='macos'
    archive_ext='tar'
    ;;

  Linux)
    load_cpu_flags
    case $machine_arch in
      x86_64)
        artifact_os='ubuntu'
        is_znver1_or_2
        detect_x86_64
        ;;
      i686)
        artifact_os='ubuntu'
        target_arch='x86-32'
        ;;
      ppc64*)
        artifact_os='ubuntu'
        detect_ppc64
        ;;
      aarch64)
        artifact_os='android'
        target_arch='armv8'
        if all_flags_present asimddp; then
          target_arch="$target_arch-dotprod"
        fi
        ;;
      armv7*)
        artifact_os='android'
        target_arch='armv7'
        if all_flags_present neon; then
          target_arch="$target_arch-neon"
        fi
        ;;
      loongarch64*)
        artifact_os='linux'
        detect_loongarch64
        ;;
      *)
        printf 'Unsupported machine type: %s\n' "$machine_arch"
        exit 1
        ;;
    esac
    archive_ext='tar'
    ;;

  MINGW*ARM64*)
    # Older ARM64 chips may be armv8, but detecting that reliably is awkward here.
    artifact_os='windows'
    target_arch='armv8-dotprod'
    archive_ext='zip'
    ;;

  CYGWIN*|MINGW*|MSYS*)
    load_cpu_flags
    is_znver1_or_2
    detect_x86_64
    artifact_os='windows'
    archive_ext='zip'
    ;;

  *)
    printf 'Unsupported system type: %s\n' "$os_kernel"
    exit 1
    ;;
esac

if [ -z "$artifact_arch" ]; then
  artifact_arch=$target_arch
fi

artifact_name="quantumox-$artifact_os-$artifact_arch.$archive_ext"

printf '%s %s\n' "$target_arch" "$artifact_name"
