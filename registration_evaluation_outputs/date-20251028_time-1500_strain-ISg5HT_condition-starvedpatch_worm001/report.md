# Registration benchmark: `date-20251028_time-1500_strain-ISg5HT_condition-starvedpatch_worm001`

18 benchmark frames (default sampling: 12 spread over the recording + 6 hardest postures); fixed frame 537; metrics on RFP inside the eroded fixed worm mask; voxel size (x, y, z) = (0.36, 0.36, 1.08) um.

Per-frame means (higher is better except `lncc_frac_lt05`, `temporal_cv`, `rfp_outside`, `fold_frac`, `logjac_std`, `runtime_s`):

| method | lncc_mean | lncc_p10 | lncc_frac_lt05 | lncc_s | edge_ncc | ncc | nmi | ssim | fg_dice | sharpness | template_sharpness | temporal_cv | rfp_outside | mask_dice | fold_frac | logjac_std | runtime_s | lncc_win_rate_vs_registered_elastix |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| warped | 0.212 | -0.12 | 0.823 | 0.374 | 0.524 | 0.706 | 1.06 | 0.313 | 0.69 | 0.0584 | 0.241 | 0.423 | 0.000413 | 0.957 | nan | nan | nan | 0 |
| registered_elastix | 0.408 | 0.0375 | 0.586 | 0.658 | 0.745 | 0.867 | 1.1 | 0.416 | 0.779 | 0.0592 | 0.543 | 0.34 | 0.00797 | nan | nan | nan | nan | 0 |
| registered_finetuned | 0.603 | 0.284 | 0.302 | 0.852 | 0.89 | 0.936 | 1.13 | 0.55 | 0.83 | 0.0528 | 0.662 | 0.211 | 0.0114 | nan | nan | nan | nan | 1 |
| baseline | 0.436 | 0.0708 | 0.549 | 0.691 | 0.766 | 0.879 | 1.1 | 0.428 | 0.787 | 0.0598 | 0.602 | 0.342 | 0.0064 | 0.938 | 0 | 0.156 | 53.6 | 0.944 |
| affine_only | 0.324 | -0.0427 | 0.696 | 0.548 | 0.688 | 0.825 | 1.08 | 0.379 | 0.747 | 0.0621 | 0.468 | 0.379 | 0.0101 | 0.93 | 0 | 3.74e-09 | 3.97 | 0 |
| baseline_iso | 0.438 | 0.0726 | 0.545 | 0.695 | 0.768 | 0.881 | 1.1 | 0.428 | 0.787 | 0.0604 | 0.61 | 0.341 | 0.00674 | 0.937 | 0 | 0.143 | 57 | 1 |
| baseline_unit | 0.408 | 0.0398 | 0.586 | 0.659 | 0.744 | 0.867 | 1.1 | 0.416 | 0.778 | 0.0586 | 0.543 | 0.34 | 0.00798 | 0.944 | 0 | 0.117 | 36 | 0.833 |
| blur:ncc_g6_be1:0.5 | 0.528 | 0.155 | 0.411 | 0.774 | 0.821 | 0.909 | 1.12 | 0.486 | 0.804 | 0.0636 | 0.733 | 0.289 | 0.00825 | 0.929 | nan | nan | 0.0711 | 1 |
| blur:ncc_g6_be1:0.75 | 0.555 | 0.182 | 0.363 | 0.78 | 0.818 | 0.914 | 1.12 | 0.512 | 0.814 | 0.0587 | 0.688 | 0.236 | 0.00823 | 0.929 | nan | nan | 0.0777 | 1 |
| blur:ncc_g6_be1:1.0 | 0.567 | 0.2 | 0.338 | 0.784 | 0.812 | 0.916 | 1.13 | 0.522 | 0.818 | 0.0539 | 0.641 | 0.208 | 0.00819 | 0.929 | nan | nan | 0.0848 | 1 |
| blur:registered_elastix:0.5 | 0.438 | 0.0492 | 0.537 | 0.665 | 0.745 | 0.876 | 1.1 | 0.451 | 0.79 | 0.0555 | 0.529 | 0.29 | 0.00806 | nan | nan | nan | 0.0819 | 1 |
| blur:registered_elastix:0.75 | 0.462 | 0.0641 | 0.49 | 0.673 | 0.744 | 0.883 | 1.11 | 0.479 | 0.799 | 0.0508 | 0.501 | 0.244 | 0.00811 | nan | nan | nan | 0.0946 | 1 |
| blur:registered_elastix:1.0 | 0.477 | 0.0765 | 0.463 | 0.681 | 0.741 | 0.887 | 1.11 | 0.492 | 0.803 | 0.0463 | 0.472 | 0.22 | 0.00811 | nan | nan | nan | 0.102 | 1 |
| fb:ncc_g3_be3>ncc_g3_be10 | 0.498 | 0.132 | 0.463 | 0.774 | 0.829 | 0.904 | 1.11 | 0.453 | 0.789 | 0.0659 | 0.755 | 0.345 | 0.00717 | 0.933 | 0 | 0.12 | 204 | 1 |
| fb:ncc_g4_be0>ncc_g6_be0>ncc_g10_be0 | 0.507 | 0.15 | 0.447 | 0.782 | 0.829 | 0.905 | 1.11 | 0.457 | 0.792 | 0.0663 | 0.754 | 0.345 | 0.00925 | 0.929 | 1.15e-05 | 0.159 | 73.7 | 1 |
| fb:ncc_g4_be0>ncc_g8_be0 | 0.499 | 0.14 | 0.458 | 0.772 | 0.824 | 0.902 | 1.11 | 0.454 | 0.79 | 0.0662 | 0.741 | 0.349 | 0.00865 | 0.928 | 1.15e-05 | 0.154 | 69.1 | 1 |
| fb:ncc_g4_be0_xfast>ncc_g6_be0_xfast>ncc_g10_be0_xfast | 0.494 | 0.133 | 0.465 | 0.767 | 0.812 | 0.898 | 1.11 | 0.452 | 0.789 | 0.0655 | 0.713 | 0.343 | 0.00939 | 0.931 | 0 | 0.137 | 19.5 | 1 |
| fb:ncc_g4_be1>ncc_g4_be10 | 0.509 | 0.15 | 0.443 | 0.784 | 0.83 | 0.906 | 1.11 | 0.458 | 0.792 | 0.0661 | 0.76 | 0.346 | 0.00771 | 0.93 | 9.61e-07 | 0.138 | 150 | 1 |
| fb:ncc_g4_be1_xfast>ncc_g4_be10_xfast | 0.492 | 0.127 | 0.467 | 0.765 | 0.81 | 0.897 | 1.11 | 0.451 | 0.787 | 0.0652 | 0.714 | 0.342 | 0.00926 | 0.932 | 0 | 0.116 | 34.4 | 1 |
| fb:ncc_g4_be3>ncc_g4_be10 | 0.494 | 0.129 | 0.467 | 0.768 | 0.824 | 0.902 | 1.11 | 0.451 | 0.788 | 0.0663 | 0.752 | 0.35 | 0.00699 | 0.93 | 0 | 0.121 | 161 | 1 |
| fb:ncc_g6_be0>ncc_g10_be0 | 0.496 | 0.135 | 0.463 | 0.769 | 0.822 | 0.901 | 1.11 | 0.452 | 0.789 | 0.0669 | 0.756 | 0.347 | 0.00921 | 0.927 | 0 | 0.14 | 35.5 | 1 |
| fb:ncc_g6_be0_xfast>ncc_g10_be0_xfast | 0.482 | 0.116 | 0.483 | 0.753 | 0.807 | 0.896 | 1.1 | 0.447 | 0.786 | 0.0657 | 0.714 | 0.346 | 0.00935 | 0.931 | 0 | 0.123 | 9.57 | 1 |
| fb:ncc_g6_be1>ncc_g6_be10 | 0.496 | 0.133 | 0.465 | 0.771 | 0.822 | 0.901 | 1.11 | 0.452 | 0.79 | 0.0668 | 0.758 | 0.344 | 0.00825 | 0.929 | 0 | 0.137 | 128 | 1 |
| fb:ncc_g6_be3>ncc_g6_be10 | 0.487 | 0.12 | 0.477 | 0.76 | 0.817 | 0.899 | 1.1 | 0.448 | 0.787 | 0.0664 | 0.743 | 0.346 | 0.0082 | 0.929 | 0 | 0.122 | 128 | 1 |
| hier:ncc_g6_be1 | 0.505 | 0.148 | 0.454 | 0.78 | 0.816 | 0.902 | 1.11 | 0.458 | 0.792 | 0.0669 | 0.75 | 0.336 | 0.00105 | 0.938 | 1.25e-05 | 0.164 | 187 | 1 |
| mi_g6_be0 | 0.474 | 0.121 | 0.5 | 0.726 | 0.776 | 0.89 | 1.11 | 0.44 | 0.809 | 0.0619 | 0.666 | 0.348 | 0.00595 | 0.923 | 0.00311 | 0.384 | 36.7 | 0.944 |
| msd_g6_be1 | 0.5 | 0.141 | 0.459 | 0.775 | 0.811 | 0.9 | 1.11 | 0.453 | 0.791 | 0.0678 | 0.755 | 0.343 | 0.00802 | 0.927 | 0.000278 | 0.182 | 116 | 1 |
| ncc_g10_be0 | 0.467 | 0.0973 | 0.505 | 0.736 | 0.804 | 0.892 | 1.1 | 0.439 | 0.782 | 0.0661 | 0.715 | 0.353 | 0.00897 | 0.929 | 0 | 0.11 | 27.3 | 1 |
| ncc_g10_be0_xfast | 0.453 | 0.0826 | 0.522 | 0.719 | 0.796 | 0.887 | 1.1 | 0.434 | 0.778 | 0.0651 | 0.688 | 0.352 | 0.00977 | 0.931 | 0 | 0.0873 | 8.77 | 1 |
| ncc_g10_be1_xfast | 0.452 | 0.0814 | 0.523 | 0.718 | 0.795 | 0.887 | 1.1 | 0.434 | 0.778 | 0.0652 | 0.688 | 0.353 | 0.00973 | 0.931 | 0 | 0.0855 | 25.3 | 1 |
| ncc_g16_be0 | 0.433 | 0.0616 | 0.55 | 0.695 | 0.784 | 0.882 | 1.1 | 0.424 | 0.774 | 0.0655 | 0.672 | 0.36 | 0.00851 | 0.929 | 0 | 0.0845 | 25.8 | 1 |
| ncc_g3_be0 | 0.537 | 0.19 | 0.407 | 0.82 | 0.818 | 0.91 | 1.11 | 0.473 | 0.802 | 0.063 | 0.726 | 0.336 | 0.00737 | 0.932 | 0.00239 | 0.394 | 74.5 | 1 |
| ncc_g3_be10 | 0.472 | 0.101 | 0.498 | 0.743 | 0.815 | 0.897 | 1.1 | 0.442 | 0.783 | 0.0659 | 0.73 | 0.351 | 0.00713 | 0.933 | 0 | 0.0967 | 186 | 1 |
| ncc_g3_be3 | 0.5 | 0.134 | 0.46 | 0.776 | 0.828 | 0.904 | 1.11 | 0.454 | 0.79 | 0.0657 | 0.75 | 0.345 | 0.00717 | 0.933 | 1.78e-05 | 0.128 | 185 | 1 |
| ncc_g4_be0 | 0.523 | 0.17 | 0.426 | 0.801 | 0.829 | 0.909 | 1.11 | 0.465 | 0.797 | 0.0656 | 0.758 | 0.342 | 0.0075 | 0.929 | 0.000439 | 0.236 | 54.7 | 1 |
| ncc_g4_be0_xfast | 0.503 | 0.143 | 0.453 | 0.778 | 0.798 | 0.898 | 1.11 | 0.457 | 0.792 | 0.0638 | 0.696 | 0.339 | 0.00935 | 0.932 | 0.000618 | 0.222 | 14.5 | 1 |
| ncc_g4_be1 | 0.512 | 0.152 | 0.441 | 0.789 | 0.832 | 0.907 | 1.11 | 0.46 | 0.793 | 0.0662 | 0.765 | 0.345 | 0.00734 | 0.93 | 3e-05 | 0.149 | 143 | 1 |
| ncc_g4_be10 | 0.471 | 0.1 | 0.499 | 0.741 | 0.813 | 0.896 | 1.1 | 0.441 | 0.783 | 0.0661 | 0.73 | 0.354 | 0.00682 | 0.93 | 0 | 0.099 | 153 | 1 |
| ncc_g4_be10_xfast | 0.463 | 0.0918 | 0.509 | 0.732 | 0.801 | 0.891 | 1.1 | 0.438 | 0.781 | 0.0654 | 0.702 | 0.349 | 0.00872 | 0.932 | 0 | 0.0875 | 28.8 | 1 |
| ncc_g4_be1_xfast | 0.496 | 0.132 | 0.462 | 0.77 | 0.801 | 0.897 | 1.11 | 0.453 | 0.789 | 0.0644 | 0.7 | 0.342 | 0.00916 | 0.932 | 0.000226 | 0.158 | 28.1 | 1 |
| ncc_g4_be3 | 0.496 | 0.13 | 0.464 | 0.771 | 0.825 | 0.903 | 1.11 | 0.452 | 0.789 | 0.0663 | 0.753 | 0.349 | 0.00708 | 0.93 | 1.14e-05 | 0.125 | 152 | 1 |
| ncc_g6_be0 | 0.5 | 0.138 | 0.459 | 0.775 | 0.82 | 0.902 | 1.11 | 0.454 | 0.791 | 0.0664 | 0.75 | 0.343 | 0.00828 | 0.928 | 0.000257 | 0.177 | 32.7 | 1 |
| ncc_g6_be0_xfast | 0.483 | 0.118 | 0.481 | 0.754 | 0.805 | 0.895 | 1.1 | 0.447 | 0.786 | 0.0655 | 0.708 | 0.345 | 0.00935 | 0.931 | 5.66e-05 | 0.135 | 9.09 | 1 |
| ncc_g6_be1 | 0.496 | 0.133 | 0.465 | 0.771 | 0.822 | 0.901 | 1.11 | 0.452 | 0.79 | 0.0668 | 0.758 | 0.344 | 0.00825 | 0.929 | 0 | 0.137 | 128 | 1 |
| ncc_g6_be10 | 0.467 | 0.0962 | 0.504 | 0.737 | 0.808 | 0.894 | 1.1 | 0.439 | 0.782 | 0.0662 | 0.725 | 0.351 | 0.00809 | 0.929 | 0 | 0.0996 | 123 | 1 |
| ncc_g6_be10_xfast | 0.46 | 0.0882 | 0.512 | 0.728 | 0.801 | 0.891 | 1.1 | 0.437 | 0.78 | 0.0654 | 0.702 | 0.35 | 0.00907 | 0.931 | 0 | 0.0864 | 28.1 | 1 |
| ncc_g6_be1_iso | 0.495 | 0.129 | 0.466 | 0.768 | 0.815 | 0.898 | 1.11 | 0.451 | 0.788 | 0.0684 | 0.77 | 0.346 | 0.0079 | 0.928 | 0 | 0.135 | 130 | 1 |
| ncc_g6_be1_mask | 0.48 | 0.113 | 0.485 | 0.751 | 0.813 | 0.905 | 1.1 | 0.446 | 0.791 | 0.0651 | 0.711 | 0.35 | 0.0112 | 0.927 | 0.000179 | 0.204 | 253 | 1 |
| ncc_g6_be3 | 0.487 | 0.12 | 0.477 | 0.76 | 0.817 | 0.899 | 1.1 | 0.448 | 0.787 | 0.0664 | 0.743 | 0.346 | 0.0082 | 0.929 | 0 | 0.122 | 128 | 1 |
| ncc_g6_be3_fast | 0.483 | 0.114 | 0.482 | 0.756 | 0.814 | 0.898 | 1.1 | 0.446 | 0.786 | 0.066 | 0.732 | 0.347 | 0.00857 | 0.93 | 0 | 0.115 | 56.4 | 1 |
| ncc_g6_be3_iso | 0.488 | 0.119 | 0.475 | 0.76 | 0.815 | 0.897 | 1.1 | 0.448 | 0.786 | 0.0686 | 0.772 | 0.347 | 0.00785 | 0.928 | 0 | 0.119 | 139 | 1 |
| ncc_g6_be3_mask | 0.471 | 0.103 | 0.497 | 0.74 | 0.807 | 0.902 | 1.1 | 0.443 | 0.789 | 0.0646 | 0.691 | 0.35 | 0.0105 | 0.928 | 0.000221 | 0.189 | 267 | 1 |
| ncc_g6_be3_xfast | 0.476 | 0.107 | 0.49 | 0.747 | 0.808 | 0.895 | 1.1 | 0.444 | 0.784 | 0.0656 | 0.717 | 0.347 | 0.00921 | 0.931 | 0 | 0.103 | 24.8 | 1 |
| ncc_g8_be0 | 0.479 | 0.112 | 0.489 | 0.749 | 0.811 | 0.896 | 1.1 | 0.444 | 0.785 | 0.0664 | 0.732 | 0.352 | 0.00873 | 0.927 | 0 | 0.125 | 29.4 | 1 |
| ncc_g8_be3_fast | 0.469 | 0.1 | 0.501 | 0.738 | 0.807 | 0.893 | 1.1 | 0.44 | 0.783 | 0.0658 | 0.716 | 0.352 | 0.0093 | 0.929 | 0 | 0.101 | 66.4 | 1 |
| ncc_g8_be3_xfast | 0.463 | 0.0937 | 0.509 | 0.73 | 0.802 | 0.891 | 1.1 | 0.438 | 0.781 | 0.0653 | 0.701 | 0.351 | 0.00973 | 0.931 | 0 | 0.091 | 26 | 1 |
| tmpl:ncc_g6_be1 | 0.483 | 0.117 | 0.483 | 0.756 | 0.811 | 0.897 | 1.1 | 0.446 | 0.788 | 0.0644 | 0.73 | 0.341 | 0.00816 | 0.927 | 4.71e-05 | 0.152 | 118 | 1 |
| wh:ncc_g6_be1: | 0.614 | 0.303 | 0.284 | 0.863 | 0.897 | 0.939 | 1.14 | 0.555 | 0.833 | 0.054 | 0.697 | 0.212 | 0.00896 | 0.953 | 0.0226 | 1.15 | 77.6 | 1 |
| wh:ncc_g6_be1:mfixed | 0.623 | 0.32 | 0.272 | 0.876 | 0.908 | 0.948 | 1.14 | 0.561 | 0.837 | 0.0534 | 0.705 | 0.209 | 0.00912 | 0.955 | 0.0239 | 1.18 | 82.4 | 1 |
| wh:ncc_g6_be1:mfixed,L3,fix40 | 0.596 | 0.271 | 0.309 | 0.841 | 0.869 | 0.937 | 1.13 | 0.544 | 0.83 | 0.0567 | 0.698 | 0.22 | 0.00903 | 0.948 | 8.03e-05 | 0.389 | 15.3 | 1 |
| wh:ncc_g6_be1:mfixed,fix20 | 0.601 | 0.28 | 0.302 | 0.848 | 0.873 | 0.938 | 1.13 | 0.546 | 0.831 | 0.0567 | 0.705 | 0.219 | 0.00924 | 0.948 | 0.000111 | 0.391 | 8.25 | 1 |
| wh:ncc_g6_be1:mfixed,fix40 | 0.6 | 0.279 | 0.302 | 0.848 | 0.873 | 0.938 | 1.13 | 0.545 | 0.831 | 0.0567 | 0.705 | 0.219 | 0.00924 | 0.948 | 2.36e-05 | 0.383 | 84 | 1 |
| wh:ncc_g6_be1:mfixed,sp0.2,fix40 | 0.592 | 0.261 | 0.317 | 0.843 | 0.873 | 0.937 | 1.13 | 0.536 | 0.827 | 0.0571 | 0.711 | 0.228 | 0.00907 | 0.946 | 6.9e-06 | 0.338 | 14.9 | 1 |
| wh:ncc_g6_be1:mwarp | 0.606 | 0.278 | 0.295 | 0.857 | 0.875 | 0.933 | 1.13 | 0.533 | 0.827 | 0.0613 | 0.776 | 0.242 | 0.00902 | 0.929 | 0.00616 | 0.564 | 41.9 | 1 |
| wh:ncc_g6_be1:mwarp,fix40 | 0.593 | 0.255 | 0.311 | 0.839 | 0.862 | 0.928 | 1.13 | 0.528 | 0.825 | 0.0615 | 0.755 | 0.246 | 0.00903 | 0.929 | 2.27e-05 | 0.322 | 52 | 1 |
| wh:ncc_g6_be1_iso: | 0.624 | 0.314 | 0.268 | 0.87 | 0.895 | 0.938 | 1.14 | 0.562 | 0.835 | 0.0528 | 0.692 | 0.195 | 0.0032 | 0.956 | 0.0208 | 1.14 | 0.529 | 0.778 |
| wh:ncc_g6_be1_iso:mfixed | 0.633 | 0.335 | 0.255 | 0.885 | 0.908 | 0.948 | 1.14 | 0.568 | 0.84 | 0.0523 | 0.701 | 0.193 | 0.00324 | 0.958 | 0.0225 | 1.18 | 0.526 | 0.778 |
| wh:ncc_g6_be1_iso:mfixed,fix40 | 0.615 | 0.299 | 0.283 | 0.863 | 0.873 | 0.94 | 1.13 | 0.554 | 0.835 | 0.0573 | 0.722 | 0.207 | 0.0027 | 0.955 | 2.8e-05 | 0.364 | 15.4 | 0.944 |
| wh:ncc_g6_be1_iso:mwarp | 0.616 | 0.291 | 0.279 | 0.866 | 0.871 | 0.933 | 1.13 | 0.541 | 0.829 | 0.0625 | 0.795 | 0.219 | 0.00284 | 0.937 | 0.0031 | 0.502 | 0.5 | 0.944 |
| wh:ncc_g6_be1_iso:mwarp,fix40 | 0.591 | 0.253 | 0.312 | 0.837 | 0.855 | 0.926 | 1.13 | 0.527 | 0.824 | 0.0623 | 0.76 | 0.247 | 0.00878 | 0.929 | 2.54e-05 | 0.326 | 13.8 | 1 |
| wh:registered_elastix: | 0.603 | 0.284 | 0.302 | nan | 0.89 | 0.936 | 1.13 | 0.55 | 0.829 | nan | 0.67 | 0.213 | nan | nan | 0.0187 | 1.06 | 47.8 | 1 |
| wh:registered_elastix:mfixed | 0.613 | 0.305 | 0.289 | nan | 0.904 | 0.946 | 1.14 | 0.556 | 0.834 | nan | 0.683 | 0.21 | nan | nan | 0.0202 | 1.1 | 49.8 | 1 |
| wh:registered_elastix:mfixed,fix40 | 0.584 | 0.254 | 0.325 | nan | 0.868 | 0.934 | 1.13 | 0.54 | 0.829 | nan | 0.65 | 0.22 | nan | nan | 4.54e-05 | 0.42 | 178 | 1 |
| wh:registered_elastix:mwarp,fix40 | 0.584 | 0.254 | 0.325 | 0.83 | 0.868 | 0.934 | 1.13 | 0.54 | 0.829 | 0.0539 | 0.65 | 0.22 | 0.0114 | nan | 4.54e-05 | 0.42 | 18.6 | 1 |

* `lncc_s`: local NCC after smoothing both images by ~0.36 um, which removes most of the advantage that resampling blur gives (blur-fair).
* `rfp_outside`: fraction of bright RFP lying outside the (dilated) fixed worm mask; `mask_dice`: the moving mask carried through the registration vs the fixed mask (mask obedience).
* `baseline_unit` (unit spacing, legacy reference) and `affine_only` are never selected.

## elastix

**Automatically selected elastix preset: `fb:ncc_g4_be0>ncc_g6_be0>ncc_g10_be0`**

| method | score | lncc_mean | lncc_p10 | edge_ncc | fold_frac_max | runtime_s | n | eligible | selected |
|---|---|---|---|---|---|---|---|---|---|
| fb:ncc_g4_be1>ncc_g4_be10 | 1 | 0.509 | 0.15 | 0.83 | 1.31e-05 | 150 | 18 | True | False |
| fb:ncc_g4_be0>ncc_g6_be0>ncc_g10_be0 | 0.997 | 0.507 | 0.15 | 0.829 | 9.01e-05 | 73.7 | 18 | True | True |
| fb:ncc_g4_be0>ncc_g8_be0 | 0.981 | 0.499 | 0.14 | 0.824 | 9.01e-05 | 69.1 | 18 | True | False |
| fb:ncc_g3_be3>ncc_g3_be10 | 0.978 | 0.498 | 0.132 | 0.829 | 0 | 204 | 18 | True | False |
| fb:ncc_g6_be0>ncc_g10_be0 | 0.974 | 0.496 | 0.135 | 0.822 | 0 | 35.5 | 18 | True | False |
| fb:ncc_g6_be1>ncc_g6_be10 | 0.973 | 0.496 | 0.133 | 0.822 | 0 | 128 | 18 | True | False |
| ncc_g6_be1 | 0.973 | 0.496 | 0.133 | 0.822 | 0 | 128 | 18 | True | False |
| fb:ncc_g4_be3>ncc_g4_be10 | 0.971 | 0.494 | 0.129 | 0.824 | 0 | 161 | 18 | True | False |
| ncc_g6_be1_iso | 0.967 | 0.495 | 0.129 | 0.815 | 0 | 130 | 18 | True | False |
| fb:ncc_g4_be0_xfast>ncc_g6_be0_xfast>ncc_g10_be0_xfast | 0.966 | 0.494 | 0.133 | 0.812 | 0 | 19.5 | 18 | True | False |
| fb:ncc_g4_be1_xfast>ncc_g4_be10_xfast | 0.961 | 0.492 | 0.127 | 0.81 | 0 | 34.4 | 18 | True | False |
| fb:ncc_g6_be3>ncc_g6_be10 | 0.955 | 0.487 | 0.12 | 0.817 | 0 | 128 | 18 | True | False |
| ncc_g6_be3 | 0.955 | 0.487 | 0.12 | 0.817 | 0 | 128 | 18 | True | False |
| ncc_g6_be3_iso | 0.955 | 0.488 | 0.119 | 0.815 | 0 | 139 | 18 | True | False |
| ncc_g6_be3_fast | 0.947 | 0.483 | 0.114 | 0.814 | 0 | 56.4 | 18 | True | False |
| fb:ncc_g6_be0_xfast>ncc_g10_be0_xfast | 0.944 | 0.482 | 0.116 | 0.807 | 0 | 9.57 | 18 | True | False |
| ncc_g8_be0 | 0.94 | 0.479 | 0.112 | 0.811 | 0 | 29.4 | 18 | True | False |
| ncc_g6_be3_xfast | 0.934 | 0.476 | 0.107 | 0.808 | 0 | 24.8 | 18 | True | False |
| ncc_g3_be10 | 0.931 | 0.472 | 0.101 | 0.815 | 0 | 186 | 18 | True | False |
| ncc_g4_be10 | 0.928 | 0.471 | 0.1 | 0.813 | 0 | 153 | 18 | True | False |
| ncc_g8_be3_fast | 0.922 | 0.469 | 0.1 | 0.807 | 0 | 66.4 | 18 | True | False |
| ncc_g6_be10 | 0.92 | 0.467 | 0.0962 | 0.808 | 0 | 123 | 18 | True | False |
| ncc_g10_be0 | 0.917 | 0.467 | 0.0973 | 0.804 | 0 | 27.3 | 18 | True | False |
| ncc_g8_be3_xfast | 0.911 | 0.463 | 0.0937 | 0.802 | 0 | 26 | 18 | True | False |
| ncc_g4_be10_xfast | 0.91 | 0.463 | 0.0918 | 0.801 | 0 | 28.8 | 18 | True | False |
| ncc_g6_be10_xfast | 0.905 | 0.46 | 0.0882 | 0.801 | 0 | 28.1 | 18 | True | False |
| ncc_g10_be0_xfast | 0.892 | 0.453 | 0.0826 | 0.796 | 0 | 8.77 | 18 | True | False |
| ncc_g10_be1_xfast | 0.891 | 0.452 | 0.0814 | 0.795 | 0 | 25.3 | 18 | True | False |
| baseline_iso | 0.859 | 0.438 | 0.0726 | 0.768 | 0 | 57 | 18 | True | False |
| ncc_g16_be0 | 0.856 | 0.433 | 0.0616 | 0.784 | 0 | 25.8 | 18 | True | False |
| baseline | 0.855 | 0.436 | 0.0708 | 0.766 | 0 | 53.6 | 18 | True | False |
| hier:ncc_g6_be1 | -inf | 0.505 | 0.148 | 0.816 | 0.000226 | 187 | 18 | False | False |
| mi_g6_be0 | -inf | 0.474 | 0.121 | 0.776 | 0.0543 | 36.7 | 18 | False | False |
| msd_g6_be1 | -inf | 0.5 | 0.141 | 0.811 | 0.00386 | 116 | 18 | False | False |
| ncc_g3_be0 | -inf | 0.537 | 0.19 | 0.818 | 0.0144 | 74.5 | 18 | False | False |
| ncc_g3_be3 | -inf | 0.5 | 0.134 | 0.828 | 0.000168 | 185 | 18 | False | False |
| ncc_g4_be0 | -inf | 0.523 | 0.17 | 0.829 | 0.00292 | 54.7 | 18 | False | False |
| ncc_g4_be0_xfast | -inf | 0.503 | 0.143 | 0.798 | 0.00235 | 14.5 | 18 | False | False |
| ncc_g4_be1 | -inf | 0.512 | 0.152 | 0.832 | 0.000523 | 143 | 18 | False | False |
| ncc_g4_be1_xfast | -inf | 0.496 | 0.132 | 0.801 | 0.00141 | 28.1 | 18 | False | False |
| ncc_g4_be3 | -inf | 0.496 | 0.13 | 0.825 | 0.000204 | 152 | 18 | False | False |
| ncc_g6_be0 | -inf | 0.5 | 0.138 | 0.82 | 0.00257 | 32.7 | 18 | False | False |
| ncc_g6_be0_xfast | -inf | 0.483 | 0.118 | 0.805 | 0.00102 | 9.09 | 18 | False | False |
| ncc_g6_be1_mask | -inf | 0.48 | 0.113 | 0.813 | 0.00321 | 253 | 18 | False | False |
| ncc_g6_be3_mask | -inf | 0.471 | 0.103 | 0.807 | 0.00398 | 267 | 18 | False | False |

Selection score = lncc_mean + 0.5*lncc_p10 + 0.5*edge_ncc; any method whose deformation folds (det J <= 0 on > 0.01% of worm voxels in any frame) is ineligible.

## WHOLISTIC: refinement of the elastix output

WHOLISTIC is only ever run **on top of** an elastix result (`wh:<source>:<opts>`), so it is scored by its change vs that source (`d_*`). It resamples linearly, and blur alone raises lncc: `blur:<source>:<sigma>` rows are the source Gaussian-smoothed with no motion. `blur_gain` is the lncc gain that blur alone gives at the variant's own sharpness (`sharp_ratio` = output / source sharpness), and `lncc_gain_vs_blur` = `d_lncc_mean - blur_gain`.

| method | kind | source | d_lncc_mean | d_lncc_s | d_lncc_p10 | d_edge_ncc | sharp_ratio | blur_gain | lncc_gain_vs_blur | d_template_sharpness | template_vs_blur | d_rfp_outside | d_mask_dice | fold_frac_max | runtime_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| blur:ncc_g6_be1:0.5 | blur | ncc_g6_be1 | 0.0317 | 0.00378 | 0.0226 | -0.000562 | 0.952 | nan | nan | -0.0249 | nan | 2.85e-06 | 0 | 0 | 0.0711 |
| blur:ncc_g6_be1:0.75 | blur | ncc_g6_be1 | 0.0584 | 0.00913 | 0.0498 | -0.00429 | 0.879 | nan | nan | -0.0697 | nan | -1.26e-05 | 0 | 0 | 0.0777 |
| blur:ncc_g6_be1:1.0 | blur | ncc_g6_be1 | 0.0712 | 0.0134 | 0.0671 | -0.00988 | 0.807 | nan | nan | -0.116 | nan | -5.74e-05 | 0 | 0 | 0.0848 |
| blur:registered_elastix:0.5 | blur | registered_elastix | 0.0297 | 0.00638 | 0.0116 | 0.000548 | 0.938 | nan | nan | -0.014 | nan | 8.2e-05 | nan | 0 | 0.0819 |
| blur:registered_elastix:0.75 | blur | registered_elastix | 0.0537 | 0.0146 | 0.0265 | -0.000499 | 0.859 | nan | nan | -0.0412 | nan | 0.000141 | nan | 0 | 0.0946 |
| blur:registered_elastix:1.0 | blur | registered_elastix | 0.0689 | 0.0225 | 0.0389 | -0.00313 | 0.783 | nan | nan | -0.0707 | nan | 0.00014 | nan | 0 | 0.102 |
| wh:ncc_g6_be1: | wh | ncc_g6_be1 | 0.118 | 0.0928 | 0.17 | 0.0747 | 0.813 | 0.0701 | 0.0482 | -0.0608 | 0.0514 | 0.000718 | 0.0244 | 0.0792 | 77.6 |
| wh:ncc_g6_be1:mfixed | wh | ncc_g6_be1 | 0.126 | 0.105 | 0.187 | 0.0863 | 0.803 | 0.0719 | 0.0546 | -0.0529 | 0.0658 | 0.000878 | 0.0265 | 0.0771 | 82.4 |
| wh:ncc_g6_be1:mfixed,L3,fix40 | wh | ncc_g6_be1 | 0.0995 | 0.0707 | 0.138 | 0.0468 | 0.852 | 0.0632 | 0.0363 | -0.0591 | 0.0281 | 0.000783 | 0.0194 | 0.000247 | 15.3 |
| wh:ncc_g6_be1:mfixed,fix20 | wh | ncc_g6_be1 | 0.105 | 0.0774 | 0.148 | 0.0511 | 0.851 | 0.0632 | 0.0415 | -0.0524 | 0.0348 | 0.000996 | 0.0195 | 0.000448 | 8.25 |
| wh:ncc_g6_be1:mfixed,fix40 | wh | ncc_g6_be1 | 0.104 | 0.0769 | 0.147 | 0.0508 | 0.852 | 0.0632 | 0.0411 | -0.0526 | 0.0345 | 0.000996 | 0.0195 | 0.000104 | 84 |
| wh:ncc_g6_be1:mfixed,sp0.2,fix40 | wh | ncc_g6_be1 | 0.0957 | 0.0729 | 0.128 | 0.0511 | 0.858 | 0.0621 | 0.0336 | -0.0469 | 0.0363 | 0.000821 | 0.0172 | 4.14e-05 | 14.9 |
| wh:ncc_g6_be1:mwarp | wh | ncc_g6_be1 | 0.11 | 0.086 | 0.145 | 0.0526 | 0.922 | 0.0426 | 0.0669 | 0.0181 | 0.0613 | 0.000775 | 0.000143 | 0.0597 | 41.9 |
| wh:ncc_g6_be1:mwarp,fix40 | wh | ncc_g6_be1 | 0.0967 | 0.068 | 0.123 | 0.0401 | 0.923 | 0.0423 | 0.0544 | -0.00274 | 0.0399 | 0.000781 | 0.000146 | 0.000105 | 52 |
| wh:ncc_g6_be1_iso: | wh | ncc_g6_be1_iso | 0.114 | 0.0854 | 0.173 | 0.0786 | 0.807 | nan | nan | -0.0784 | nan | 0.000812 | 0.0234 | 0.0409 | 0.529 |
| wh:ncc_g6_be1_iso:mfixed | wh | ncc_g6_be1_iso | 0.123 | 0.1 | 0.193 | 0.0914 | 0.799 | nan | nan | -0.0691 | nan | 0.000854 | 0.0258 | 0.0398 | 0.526 |
| wh:ncc_g6_be1_iso:mfixed,fix40 | wh | ncc_g6_be1_iso | 0.106 | 0.0766 | 0.156 | 0.0537 | 0.838 | nan | nan | -0.0479 | nan | 0.000688 | 0.0185 | 9.59e-05 | 15.4 |
| wh:ncc_g6_be1_iso:mwarp | wh | ncc_g6_be1_iso | 0.107 | 0.0796 | 0.148 | 0.0518 | 0.912 | nan | nan | 0.0248 | nan | 0.000827 | 0.000221 | 0.0132 | 0.5 |
| wh:ncc_g6_be1_iso:mwarp,fix40 | wh | ncc_g6_be1_iso | 0.0968 | 0.0687 | 0.124 | 0.0403 | 0.914 | nan | nan | -0.0098 | nan | 0.000877 | 0.000681 | 0.000122 | 13.8 |
| wh:registered_elastix: | wh | registered_elastix | 0.195 | nan | 0.247 | 0.146 | nan | nan | nan | 0.127 | nan | nan | nan | 0.0714 | 47.8 |
| wh:registered_elastix:mfixed | wh | registered_elastix | 0.205 | nan | 0.267 | 0.159 | nan | nan | nan | 0.141 | nan | nan | nan | 0.0708 | 49.8 |
| wh:registered_elastix:mfixed,fix40 | wh | registered_elastix | 0.176 | nan | 0.216 | 0.123 | nan | nan | nan | 0.107 | nan | nan | nan | 0.000189 | 178 |
| wh:registered_elastix:mwarp,fix40 | wh | registered_elastix | 0.176 | 0.171 | 0.216 | 0.123 | 0.914 | 0.0369 | 0.139 | 0.107 | 0.13 | 0.00339 | nan | 0.000189 | 18.6 |

**Automatically selected WHOLISTIC variant: `wh:ncc_g6_be1:mfixed,sp0.2,fix40`** (wh:ncc_g6_be1:mfixed,sp0.2,fix40 improves on ncc_g6_be1: d_lncc_s +0.073, lncc gain beyond blur +0.034, no folds)

A variant is eligible only if it does not fold, `d_lncc_s` > 0.01, `lncc_gain_vs_blur` > 0, `template_vs_blur` > 0 (temporal template sharper than with the same blur alone) and `d_rfp_outside` <= 0.005; only variants on the best single elastix preset (`@best`, which production refines) are considered when they exist.

| method | source | d_lncc_s | lncc_gain_vs_blur | template_vs_blur | eligible | why_not | selected |
|---|---|---|---|---|---|---|---|
| wh:ncc_g6_be1:mfixed,sp0.2,fix40 | ncc_g6_be1 | 0.0729 | 0.0336 | 0.0363 | True |  | True |
| wh:registered_elastix:mwarp,fix40 | registered_elastix | 0.171 | 0.139 | 0.13 | False | folds | False |
| wh:ncc_g6_be1:mfixed | ncc_g6_be1 | 0.105 | 0.0546 | 0.0658 | False | folds | False |
| wh:ncc_g6_be1_iso:mfixed | ncc_g6_be1_iso | 0.1 | nan | nan | False | folds, no blur control | False |
| wh:ncc_g6_be1: | ncc_g6_be1 | 0.0928 | 0.0482 | 0.0514 | False | folds | False |
| wh:ncc_g6_be1:mwarp | ncc_g6_be1 | 0.086 | 0.0669 | 0.0613 | False | folds | False |
| wh:ncc_g6_be1_iso: | ncc_g6_be1_iso | 0.0854 | nan | nan | False | folds, no blur control | False |
| wh:ncc_g6_be1_iso:mwarp | ncc_g6_be1_iso | 0.0796 | nan | nan | False | folds, no blur control | False |
| wh:ncc_g6_be1:mfixed,fix20 | ncc_g6_be1 | 0.0774 | 0.0415 | 0.0348 | False | folds | False |
| wh:ncc_g6_be1:mfixed,fix40 | ncc_g6_be1 | 0.0769 | 0.0411 | 0.0345 | False | folds | False |
| wh:ncc_g6_be1_iso:mfixed,fix40 | ncc_g6_be1_iso | 0.0766 | nan | nan | False | no blur control | False |
| wh:ncc_g6_be1:mfixed,L3,fix40 | ncc_g6_be1 | 0.0707 | 0.0363 | 0.0281 | False | folds | False |
| wh:ncc_g6_be1_iso:mwarp,fix40 | ncc_g6_be1_iso | 0.0687 | nan | nan | False | folds, no blur control | False |
| wh:ncc_g6_be1:mwarp,fix40 | ncc_g6_be1 | 0.068 | 0.0544 | 0.0399 | False | folds | False |
| wh:registered_elastix: | registered_elastix | nan | nan | nan | False | folds, no lncc_s gain, no blur control | False |
| wh:registered_elastix:mfixed | registered_elastix | nan | nan | nan | False | folds, no lncc_s gain, no blur control | False |
| wh:registered_elastix:mfixed,fix40 | registered_elastix | nan | nan | nan | False | folds, no lncc_s gain, no blur control | False |

## Worm masks

Mask vs Otsu worm signal (z-max RFP), before registration: signal outside the mask 0.000 (moving frames, mean) / 0.000 (fixed); mask area without signal 0.657 / 0.725. See `mask_looseness.csv` and `figures/mask_looseness.png`. The masks are 2D (Y, X) and broadcast through z; elastix uses them only to choose metric samples, so they do not force signal to stay inside the worm. The `_mask` presets add a mask-alignment stage for that.

Figures (`figures/`): metrics_boxplots.png, paired_lncc_vs_registered_elastix.png, mask_looseness.png, and for showcase frames [5, 324]: *_multiplanar, *_overlay (cyan = fixed mask), *_residuals, *_deformation.
