import numpy as np
from scipy import signal
import matplotlib.pyplot as plt
def design_cheby2_bandstop(fs, fpass1, fpass2, fstop1, fstop2, stopband_atten, plots=False):    
    """
    fs= sampling frequency
    fpass1,fpass2= passband edges (a little outside of stopband edges)
    fstop1,fstop2= stopband edges
    stopband_atten= stopband attenuation
    returns a vector of noise to be added to sound file
    for our project: fpass1 and fpass2 could be 5500 and 8500, fs 6000 and 8000
    """
    T = 1/fs
    
    # frequency norm
    wp1 = fpass1*2*np.pi/fs
    wp2 = fpass2*2*np.pi/fs
    ws1 = fstop1*2*np.pi/fs
    ws2 = fstop2*2*np.pi/fs
    
    # prewarping
    Omega_p1 = (2/T)*np.tan(wp1/2) 
    Omega_p2 = (2/T)*np.tan(wp2/2)
    Omega_s1 = (2/T)*np.tan(ws1/2)
    Omega_s2 = (2/T)*np.tan(ws2/2)
    Omega_0 = np.sqrt(Omega_s1*Omega_s2)
    B = Omega_s2-Omega_s1
    Omega_lp_p1 = abs(B*Omega_p1/(Omega_0**2 - Omega_p1**2))
    Omega_lp_p2 = abs(B*Omega_p2/(Omega_0**2 - Omega_p2**2))
    Omega_lp_s1 = abs(B*Omega_s1/(Omega_0**2 - Omega_s1**2))
    Omega_lp_s2 = abs(B*Omega_s2/(Omega_0**2 - Omega_s2**2))
    Omega_p = max(Omega_lp_p1, Omega_lp_p2)
    Omega_s = min(Omega_lp_s1, Omega_lp_s2)

    N, Wn = signal.cheb2ord(Omega_p, Omega_s, 1, stopband_atten, analog=True)
    b,a = signal.cheby2(N,stopband_atten,Wn,btype="low",analog=True)
    b_bs,a_bs = signal.lp2bs(b,a,wo=Omega_0,bw=B)
    bz,az = signal.bilinear(b_bs,a_bs,fs)
    w_gd, gd = signal.group_delay((bz,az),w=4090,fs=fs)
    
    w, H = signal.freqz(bz, az, worN=8192, fs=fs)
    if plots == True: 
        plt.figure(figsize=(10,5)) #magnitude response
        plt.semilogx(w, 20*np.log10(np.abs(H)))
        plt.grid(True)
        plt.xlabel("Frequency [Hz]")
        plt.ylabel("Magnitude [dB]")
        plt.title("Chebyshev II Bandstop Filter")
        plt.axvline(5500,color="g",linestyle="--")
        plt.axvline(6000,color="r",linestyle="--")
        plt.axvline(8000,color="r",linestyle="--")
        plt.axvline(8500,color="g",linestyle="--")
        plt.show()

        plt.figure(figsize=(6,3)) #phase response
        plt.semilogx(w,np.unwrap(np.angle(H)))
        plt.grid(True)
        plt.xlim(4e3, 10e3)
        plt.xlabel("Frequency [Hz]")
        plt.ylabel("Phase [rad]")
        plt.title("Phase Response")
        plt.show()

        z,p,k = signal.tf2zpk(bz,az) #Pole-zero plot
        theta = np.linspace(0,2*np.pi,1000)
        plt.figure(figsize=(3,3))
        plt.plot(np.cos(theta),np.sin(theta),'k--')
        plt.scatter(np.real(z),np.imag(z),marker='o',label='Zeros')
        plt.scatter(np.real(p),np.imag(p),marker='x',label='Poles')
        plt.axis('equal')
        plt.grid(True)
        plt.legend()
        plt.xlabel('Real')
        plt.ylabel('Imaginary')
        plt.title('Pole-Zero Map')
        plt.show()

        imp = np.zeros(500) #Impulse response
        imp[0] = 1
        h = signal.lfilter(bz,az,imp)
        plt.figure(figsize=(10,4))
        plt.stem(h)
        plt.grid(True)
        plt.xlabel('n')
        plt.ylabel('h[n]')
        plt.title('Impulse Response')
        plt.show()

        plt.figure(figsize=(7,3)) #Group delay plot
        plt.semilogx(w_gd[1:], gd[1:])
        plt.grid(True, which="both")
        plt.xlabel("Frequency [Hz]")
        plt.ylabel("Group Delay [samples]")
        plt.title("Group Delay")
        plt.axvline(5500,color="g",linestyle="--")
        plt.axvline(6000,color="r",linestyle="--")
        plt.axvline(8000,color="r",linestyle="--")
        plt.axvline(8500,color="g",linestyle="--")
        plt.xlim([4000,10000])
        plt.show()


    return bz, az