'''
test_tthoffset.py
=================
Tests for the constant-wavelength 2theta offset polynomial
f(thB) = sum_n c_n*thB**n (thB = Bragg angle in radians, f in deg 2theta),
stored as TThOff1...TThOffN in the instrument parameters: helper routines
in :mod:`~GSASII.GSASIIlattice`, peak positions and their derivatives in
:mod:`~GSASII.GSASIIstrMath`, validation and advisories in refinements,
the parameter impact computation and CIF export.
'''

import os
import sys
import io
import gc
import copy
import warnings
import contextlib
import numpy as np
import numpy.ma as ma
import numpy.testing as npt
import pytest

import importlib.util
if importlib.util.find_spec('GSASII') is None: # hack path if GSASII not installed into Python
    home = os.path.dirname(__file__)
    sys.path.append(os.path.dirname(home))
import GSASII.GSASIIlattice as G2lat
import GSASII.GSASIIspc as G2spc
import GSASII.GSASIIstrMath as G2stMth
import GSASII.GSASIIstrIO as G2stIO
import GSASII.GSASIIstrMain as G2stMn
import GSASII.GSASIImapvars as G2mv
import GSASII.GSASIIfiles as G2fil
import GSASII.GSASIIobj as G2obj
import GSASII.GSASIIscriptable as G2sc

LAB6 = '''data_LaB6
_cell_length_a 4.15692
_cell_length_b 4.15692
_cell_length_c 4.15692
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P m -3 m'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
La1 La 0 0 0 1 0.005
B1 B 0.1975 0.5 0.5 1 0.005
'''

SYNCH = '''#GSAS-II instrument parameter file; do not add/delete items!
Type:PXC
Lam:0.4579
Zero:0.0
Polariz.:0.99
U:0.5
V:-0.2
W:0.3
X:0.0
Y:0.3
Z:0.0
SH/L:0.001
Azimuth:0.0
Bank:1
'''

TOF = '''#GSAS-II instrument parameter file; do not add/delete items!
Type:PNT
Bank:1
fltPath:63.18
2-theta:90.0
difC:22586.0
difA:-1.5
difB:0.0
Zero:2.0
alpha:1.0
beta-0:0.035
beta-1:0.006
beta-q:0.0
sig-0:0.0
sig-1:40.0
sig-2:0.0
sig-q:0.0
X:0.0
Y:0.0
Z:0.0
Azimuth:0.0
'''

@contextlib.contextmanager
def quiet():
    'suppress (and capture) console output'
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        yield buf

def addTerms(Inst,coeffs,refine=False):
    'replace the 2theta offset terms in Inst (Inst[0]) by coeffs'
    G2lat.replaceTThOff(Inst,{})
    for n,c in enumerate(coeffs):
        Inst['TThOff%d'%(n+1)] = [c,c,refine]

def makeProject(tmp_path,name='synch',Tmin=1.,Tmax=40.,Tstep=0.004,inst=SYNCH):
    'simulated LaB6 histogram (fast: ~0.1 s per refinement cycle)'
    cif = os.path.join(tmp_path,'LaB6.cif')
    with open(cif,'w') as fp: fp.write(LAB6)
    ip = os.path.join(tmp_path,name+'.instprm')
    with open(ip,'w') as fp: fp.write(inst)
    with quiet():
        gpx = G2sc.G2Project(newgpx=os.path.join(tmp_path,name+'.gpx'))
        ph = gpx.add_phase(cif,phasename='LaB6')
        h = gpx.add_simulated_powder_histogram(name,ip,Tmin,Tmax,Tstep=Tstep,phases=[ph])
    return gpx,h,ph

def simulate(gpx,h,coeffs,zero=0.0):
    '''Replace the observed pattern by a noiseless one computed with the
    given offset polynomial & Zero, plus a constant background (in the model)
    '''
    Inst = h.data['Instrument Parameters'][0]
    addTerms(Inst,coeffs)
    Inst['Zero'][1] = zero
    gpx.set_Controls('cycles',0)
    with quiet():
        gpx.refine()
    yc = np.array(h.getdata('ycalc'))
    B = 0.01*yc.max()
    bk = h.data['Background'][0]
    B0 = bk[3]
    bk[0] = 'chebyschev-1'; bk[1] = False; bk[2] = 1; del bk[3:]; bk.append(B0+B)
    y = yc+B
    h.data['data'][1][1][:] = y
    h.data['data'][1][2][:] = 1./np.maximum(y,1.)

def loadCalc(gpxfile):
    '''set up a parmDict etc. as is done in G2strMain.Refine
    '''
    from GSASII import pytexture as ptx
    ptx.pyqlmninit()
    G2mv.InitVars()
    parmDict = {}
    Controls = G2stIO.GetControls(gpxfile)
    calcControls = {}
    calcControls.update(Controls)
    Histograms,Phases = G2stIO.GetUsedHistogramsAndPhases(gpxfile)
    rigidbodyDict = G2stIO.GetRigidBodies(gpxfile)
    rbIds = rigidbodyDict.get('RBIds',{'Vector':[],'Residue':[]})
    rbVary,rbDict = G2stIO.GetRigidBodyModels(rigidbodyDict,Print=False)
    (Natoms,atomIndx,phaseVary,phaseDict,pawleyLookup,FFtables,EFtables,ORBtables,BLtables,
         MFtables,maxSSwave) = G2stIO.GetPhaseData(Phases,{},rbIds,Print=False)
    calcControls.update(dict(atomIndx=atomIndx,Natoms=Natoms,FFtables=FFtables,EFtables=EFtables,
        ORBtables=ORBtables,BLtables=BLtables,MFtables=MFtables,maxSSwave=maxSSwave))
    hapVary,hapDict,controlDict = G2stIO.GetHistogramPhaseData(Phases,Histograms,Controls=calcControls,Print=False)
    calcControls.update(controlDict)
    histVary,histDict,histDict1,controlDict = G2stIO.GetHistogramData(Histograms,Print=False)
    calcControls.update(controlDict)
    for d in (rbDict,phaseDict,hapDict,histDict):
        parmDict.update(d)
    G2stIO.GetFprime(calcControls,Histograms)
    name = list(Histograms.keys())[0]
    H = Histograms[name]
    hfx = ':%d:'%H['hId']
    Limits = calcControls[hfx+'Limits']
    x = H['Data'][0]
    x = x[np.searchsorted(x,Limits[0]):np.searchsorted(x,Limits[1])+1]
    return dict(Histograms=Histograms,Phases=Phases,parmDict=parmDict,calcControls=calcControls,
        pawleyLookup=pawleyLookup,rigidbodyDict=rigidbodyDict,histDict1=histDict1,name=name,H=H,x=x)

def calcProfile(S):
    yc,yb = G2stMth.getPowderProfile(S['parmDict'],S['histDict1'],S['x'],[],S['H'],S['Phases'],
        S['calcControls'],S['pawleyLookup'],S['name'])
    return yc+yb

def calcDerv(S,varylist):
    return G2stMth.getPowderProfileDerv([S['parmDict'],S['x'],varylist,S['H'],S['Phases'],S['rigidbodyDict'],
        S['calcControls'],S['pawleyLookup'],[],0,1,S['name']])[0]

class DummyDlg(object):
    'stands in for the GUI progress dialog so that Refine returns Rvals'
    def __getattr__(self,name):
        return lambda *args,**kwargs: (True,False)

#==============================================================================
# helper routines (GSASIIlattice)
#==============================================================================
def test_helpers():
    'getTThOffCoeffs, TThOffset & TThOffBragg'
    Inst = {'Type':['PXC','PXC'],'Lam':[1.5,1.5,False],'Zero':[0.,0.,False]}
    assert G2lat.getTThOffCoeffs(Inst,inst=True) == []
    addTerms(Inst,[0.1,-0.2,0.05])
    assert G2lat.getTThOffCoeffs(Inst,inst=True) == [0.1,-0.2,0.05]
    parmDict = {':3:TThOff1':0.1,':3:TThOff2':-0.2,':3:TThOff4':9.}
    assert G2lat.getTThOffCoeffs(parmDict,':3:') == [0.1,-0.2]   # contiguous only
    assert G2lat.getTThOffCoeffs(parmDict,':2:') == []
    assert G2lat.getTThOffKeys(Inst) == ['TThOff1','TThOff2','TThOff3']
    # f and df/dthB
    c = [0.1,-0.2,0.05]
    th = np.linspace(0.01,1.4,50)
    f,dfdth = G2lat.TThOffset(th,c)
    npt.assert_allclose(f,0.1*th-0.2*th**2+0.05*th**3,rtol=1e-14)
    h = 1e-6
    npt.assert_allclose(dfdth,(G2lat.TThOffset(th+h,c)[0]-G2lat.TThOffset(th-h,c)[0])/(2*h),rtol=1e-7)
    assert G2lat.TThOffset(0.5,[]) == (0.,0.)
    # inversion: scalar, array, masked array
    tthB = np.linspace(2.,160.,100)
    tth = tthB+G2lat.TThOffset(np.pi*tthB/360.,c)[0]
    npt.assert_allclose(G2lat.TThOffBragg(tth,c),tthB,atol=1e-9)
    assert abs(G2lat.TThOffBragg(float(tth[10]),c)-tthB[10]) < 1e-9
    mtth = ma.array(tth,mask=tth<30.)
    res = G2lat.TThOffBragg(mtth,c)
    assert isinstance(res,ma.MaskedArray)
    npt.assert_array_equal(res.mask,mtth.mask)
    npt.assert_allclose(res.compressed(),tthB[tth>=30.],atol=1e-9)
    # large offsets (strong f') still converge
    cBig = [2.,-1.5,0.8]
    tthBig = tthB+G2lat.TThOffset(np.pi*tthB/360.,cBig)[0]
    npt.assert_allclose(G2lat.TThOffBragg(tthBig,cBig),tthB,atol=1e-9)
    # no terms: input returned unchanged
    assert G2lat.TThOffBragg(tth,[]) is tth
    assert not [cc for cc in (c,cBig) if tuple(cc) in G2lat.TThOffBraggWarned]
    # unphysical coefficients (1+f' < 0): no exception, one warning per set of coefficients
    with quiet() as buf:
        G2lat.TThOffBragg(tth,[-150.])
        G2lat.TThOffBragg(float(tth[5]),[-150.])
        G2lat.TThOffBragg(mtth,[-150.])
    assert buf.getvalue().count('cannot be inverted') == 1

def test_checkTThOff():
    'validation of the TThOff terms'
    Inst = {'Type':['PXC','PXC'],'Lam':[1.5,1.5,False],'Zero':[0.,0.,False]}
    assert G2lat.checkTThOff(Inst) == 0
    addTerms(Inst,[0.1,0.2,0.3])
    assert G2lat.checkTThOff(Inst) == 3
    for typ in ('PNC','PXB','PNB','PXA'):
        Inst['Type'] = [typ,typ]
        assert G2lat.checkTThOff(Inst) == 3
    Inst['Type'] = ['PXC','PXC']
    bad = []
    I = dict(Inst); del I['TThOff2']; bad.append((I,'contiguous'))      # gap
    I = dict(Inst); del I['TThOff1']; bad.append((I,'contiguous'))      # not starting at 1
    I = dict(Inst); I['TThOff0'] = [0.,0.,False]; bad.append((I,'Invalid'))
    I = dict(Inst); I['TThOffA'] = [0.,0.,False]; bad.append((I,'Invalid'))
    I = dict(Inst); I['TThOff04'] = [0.,0.,False]; bad.append((I,'Invalid'))
    I = dict(Inst); I['TThOff2'] = ['x','x',False]; bad.append((I,'Invalid value'))
    I = dict(Inst); I['TThOff2'] = 0.2; bad.append((I,'Invalid value'))
    I = dict(Inst); I['TThOff2'] = [np.nan,np.nan,False]; bad.append((I,'Invalid value'))
    I = dict(Inst); addTerms(I,(G2lat.TThOffMAXN+1)*[0.]); bad.append((I,'Too many'))
    I = dict(Inst); I['Type'] = ['PNT','PNT']; bad.append((I,'constant wavelength'))
    I = dict(Inst); I['Type'] = ['PXE','PXE']; bad.append((I,'constant wavelength'))
    for I,msg in bad:
        with pytest.raises(ValueError,match=msg):
            G2lat.checkTThOff(I)
    I = dict(Inst); addTerms(I,G2lat.TThOffMAXN*[0.])
    assert G2lat.checkTThOff(I) == G2lat.TThOffMAXN

def test_replaceTThOff():
    'replace semantics: stale terms in the destination are removed'
    dst = {'Type':['PXC','PXC'],'Zero':[0.,0.,False]}
    addTerms(dst,[1.,2.,3.,4.],True)
    src = {'Type':['PXC','PXC'],'Zero':[0.1,0.1,False]}
    addTerms(src,[0.5,0.6])
    assert G2lat.replaceTThOff(dst,src) == 2
    assert G2lat.getTThOffKeys(dst) == ['TThOff1','TThOff2']
    assert dst['TThOff2'] == [0.6,0.6,False]
    assert dst['TThOff1'] is not src['TThOff1']     # copies
    assert dst['Zero'] == [0.,0.,False]             # other entries untouched
    assert G2lat.replaceTThOff(dst,{'Zero':[1,1,False]}) == 0
    assert G2lat.getTThOffKeys(dst) == []

def test_Dsp2pos_Pos2dsp():
    'd-spacing <-> 2theta conversions include the offset; unchanged without it'
    Inst = {'Type':['PXC','PXC'],'Lam':[1.54,1.54,False],'Zero':[0.03,0.03,False]}
    dsp = 1.234
    pos0 = 2.0*np.degrees(np.arcsin(1.54/(2.*dsp)))+0.03
    assert G2lat.Dsp2pos(Inst,dsp) == pos0
    assert G2lat.Pos2dsp(Inst,pos0) == 1.54/(2.0*np.sin(np.radians((pos0-0.03)/2.)))
    c = [0.06,-0.1,0.04]
    addTerms(Inst,c)
    pos = G2lat.Dsp2pos(Inst,dsp)
    npt.assert_allclose(pos,pos0+G2lat.TThOffset(np.arcsin(1.54/(2.*dsp)),c)[0],rtol=1e-14)
    npt.assert_allclose(G2lat.Pos2dsp(Inst,pos),dsp,rtol=1e-12)
    # getPeakPos (used by instrument calibration) agrees with Dsp2pos
    parmdict = {key:Inst[key][1] for key in Inst if key != 'Type'}
    npt.assert_allclose(G2lat.getPeakPos('PXC',parmdict,dsp),pos,rtol=1e-14)
    # arrays & masked arrays (as used in plotting)
    dsps = np.linspace(0.8,5.,30)
    poss = np.array([G2lat.Dsp2pos(Inst,d) for d in dsps])
    npt.assert_allclose(G2lat.getPeakPos('PXC',parmdict,dsps),poss,rtol=1e-14)
    npt.assert_allclose(G2lat.Pos2dsp(Inst,poss),dsps,rtol=1e-12)
    mposs = ma.array(poss,mask=poss>60.)
    res = G2lat.Pos2dsp(Inst,mposs)
    npt.assert_array_equal(res.mask,mposs.mask)
    npt.assert_allclose(res.compressed(),dsps[poss<=60.],rtol=1e-12)
    # TOF unaffected by TThOff entries (they are rejected at refinement)
    TInst = {'Type':['PNT','PNT'],'difC':[22000.,22000.,False],'difA':[0.,0.,False],
        'difB':[0.,0.,False],'Zero':[1.,1.,False]}
    p0 = G2lat.Dsp2pos(TInst,dsp)
    addTerms(TInst,c)
    assert G2lat.Dsp2pos(TInst,dsp) == p0

#==============================================================================
# peak positions & derivatives (GSASIIstrMath), position level
#==============================================================================
def _posSetup(coeffs,histType='PXC',instType='Debye-Scherrer'):
    hfx,pfx,phfx = ':0:','0::','0:0:'
    SGData = G2spc.SpcGroup('P 4/m m m')[1]
    A = G2lat.cell2A([4.2,4.2,6.1,90.,90.,90.])
    # N.B. Zero & geometry terms are zero: the Dij derivative uses the observed position
    # including them (pre-existing approximation), so it is exact only without them
    parmDict = {hfx+'Lam':1.54,hfx+'Zero':0.,hfx+'Gonio. radius':200.,hfx+'Shift':0.,
        hfx+'Transparency':0.,hfx+'DisplaceX':0.,hfx+'DisplaceY':0.,phfx+'LayerDisp':0.,
        phfx+'D11':2.e-5,phfx+'D33':-1.e-5}
    for i in range(6):
        parmDict[pfx+'A%d'%i] = A[i]
    for n,c in enumerate(coeffs):
        parmDict[hfx+'TThOff%d'%(n+1)] = c
    calcControls = {hfx+'histType':histType,hfx+'instType':instType}
    return hfx,pfx,phfx,SGData,parmDict,calcControls

def _pos(hkl,S,Avals=None,wave=None):
    hfx,pfx,phfx,SGData,parmDict,calcControls = S
    Dij = G2stMth.GetDij(phfx,SGData,parmDict)
    if Avals is None:
        Avals = [parmDict[pfx+'A%d'%i] for i in range(6)]
    A = [Avals[i]+Dij[i] for i in range(6)]
    if wave is None:
        wave = parmDict[hfx+'Lam']
    refl = np.zeros(20)
    refl[:3] = hkl
    refl[5] = G2stMth.GetReflPos(refl,0,wave,A,pfx,hfx,phfx,calcControls,parmDict)
    return refl,A

def _analytic(hkl,S,fac=True):
    'derivatives as computed in getPowderProfileDerv'
    hfx,pfx,phfx,SGData,parmDict,calcControls = S
    refl,A = _pos(hkl,S)
    wave = parmDict[hfx+'Lam']
    c = G2lat.getTThOffCoeffs(parmDict,hfx)
    thB = np.arcsin(wave/(2.0*refl[4]))
    f,dfdth = G2lat.TThOffset(thB,c)
    tthOff = (f,1.0+dfdth*np.pi/360.) if fac else (f,1.0)
    dpdA,dpdw,dpdZ,dpdSh,dpdTr,dpdX,dpdY,dpdV = G2stMth.GetReflPosDerv(refl,0,wave,A,pfx,hfx,phfx,
        calcControls,parmDict,tthOff)
    dDij = G2stMth.GetHStrainShiftDerv(refl,0,SGData,phfx,hfx,calcControls,parmDict,tthOff)
    der = {hfx+'Zero':dpdZ,hfx+'Lam':dpdw,phfx+'D11':dDij[phfx+'D11'],phfx+'D33':dDij[phfx+'D33']}
    for i in range(6):
        der[pfx+'A%d'%i] = dpdA[i]
    for n in range(1,len(c)+1):
        der[hfx+'TThOff%d'%n] = thB**n
    return der

def _numeric(hkl,S,name,step):
    hfx,pfx,phfx,SGData,parmDict,calcControls = S
    if name.startswith(pfx+'A'):
        i = int(name[-1])
        Avals = [parmDict[pfx+'A%d'%j] for j in range(6)]
        Avals[i] += step
        pp = _pos(hkl,S,Avals)[0][5]
        Avals[i] -= 2*step
        pm = _pos(hkl,S,Avals)[0][5]
        return (pp-pm)/(2*step)
    if name == hfx+'Lam':
        wave = parmDict[name]
        return (_pos(hkl,S,wave=wave+step)[0][5]-_pos(hkl,S,wave=wave-step)[0][5])/(2*step)
    v0 = parmDict[name]
    parmDict[name] = v0+step
    pp = _pos(hkl,S)[0][5]
    parmDict[name] = v0-step
    pm = _pos(hkl,S)[0][5]
    parmDict[name] = v0
    return (pp-pm)/(2*step)

@pytest.mark.parametrize('histType,instType',[('PXC','Debye-Scherrer'),('PNC','Debye-Scherrer'),
    ('PXC','Bragg-Brentano'),('PXB','Debye-Scherrer')])
def test_position_derivatives(histType,instType):
    '''analytic position derivatives (with the (1+f') chain factor, f' = df/dthB*pi/360,
    and f removed before tan(theta) for Dij) agree with numerical ones
    '''
    coeffs = [0.3,-0.4,0.25,0.05,-0.03,0.01]  # large f' so that chain-factor errors show
    S = _posSetup(coeffs,histType,instType)
    hfx,pfx,phfx = S[:3]
    steps = {hfx+'Zero':1e-4,hfx+'Lam':1e-7,phfx+'D11':1e-8,phfx+'D33':1e-8}
    steps.update({pfx+'A%d'%i:1e-8 for i in range(6)})
    steps.update({hfx+'TThOff%d'%n:1e-3 for n in range(1,7)})
    for hkl in ([1,2,3],[3,1,4],[2,2,1],[1,0,0]):
        der = _analytic(hkl,S)
        derNoFac = _analytic(hkl,S,fac=False)
        for name,step in steps.items():
            num = _numeric(hkl,S,name,step)
            npt.assert_allclose(der[name],num,rtol=2e-6,atol=1e-9,err_msg=f'{name} {hkl}')
            if name.split(':')[-1] in ['Lam','A0','A2','D11','D33'] and abs(num) > 1e-6:
                # the chain factor matters (test is sensitive to it)
                assert abs(derNoFac[name]-num) > 1e-4*abs(num), name

def test_position_bitidentity():
    'keys absent vs. present at zero: identical positions & derivatives'
    for hkl in ([1,2,3],[2,0,0]):
        S0 = _posSetup([])
        SZ = _posSetup([0.,0.,0.])
        r0 = _pos(hkl,S0)[0]
        rZ = _pos(hkl,SZ)[0]
        npt.assert_array_equal(r0,rZ)
        d0 = _analytic(hkl,S0)
        dZ = _analytic(hkl,SZ)
        for name in d0:
            assert np.array_equal(d0[name],dZ[name]), name

#==============================================================================
# profile level: bit identity & derivatives; refinement
#==============================================================================
def test_profile_bitidentity(tmp_path):
    '''profile, reflection list & Jacobian are identical with the keys absent or
    present with all c=0; TThOff derivatives are nonzero
    '''
    gpx,h,ph = makeProject(tmp_path,Tmin=2.,Tmax=30.,Tstep=0.004)
    Inst = h.data['Instrument Parameters'][0]
    Inst['Zero'][1] = 0.01
    h.data['Sample Parameters']['DisplaceX'][0] = 3.
    gpx.set_Controls('cycles',0)
    res = {}
    for key,coeffs in (('absent',[]),('zero',[0.,0.,0.])):
        addTerms(Inst,coeffs)
        with quiet():
            gpx.refine()
        S = loadCalc(gpx.filename)
        y = calcProfile(S)
        refl = np.array(S['H']['Reflection Lists']['LaB6']['RefList'])
        vl = [':0:Zero',':0:Lam',':0:DisplaceX',':0:U',':0:Scale','0::A0','0:0:D11','0:0:eA',
            '0::AUiso:0','0::dAx:1']
        vlT = vl+[':0:TThOff1',':0:TThOff2',':0:TThOff3']
        J = calcDerv(S,vlT if coeffs else vl)
        res[key] = (y,refl,J)
    y0,r0,J0 = res['absent']
    yZ,rZ,JZ = res['zero']
    assert np.array_equal(y0,yZ)
    assert np.array_equal(r0,rZ)
    assert np.array_equal(J0,JZ[:len(J0)])
    assert np.all(np.max(np.abs(JZ[len(J0):]),axis=1) > 0.)

def test_profile_derivatives(tmp_path):
    '''profile-level analytic vs numerical derivatives for c_n (steps scaled to give
    a 1e-3 deg shift at the high-angle end; points with small shifts masked, as
    the profile functions are single precision), Zero, Lam & cell
    '''
    gpx,h,ph = makeProject(tmp_path,Tmin=2.,Tmax=30.,Tstep=0.004)
    Inst = h.data['Instrument Parameters'][0]
    addTerms(Inst,[0.06,-0.1,0.04])
    Inst['Zero'][1] = 0.01
    gpx.set_Controls('cycles',0)
    with quiet():
        gpx.refine()
    S = loadCalc(gpx.filename)
    pd = S['parmDict']
    names = [':0:TThOff1',':0:TThOff2',':0:TThOff3',':0:Zero',':0:Lam','0::A0']
    calcProfile(S)
    J = calcDerv(S,names)
    thmax = np.radians(S['x'][-1]/2.)
    for i,name in enumerate(names):
        if 'TThOff' in name:
            n = int(name[-1])
            step = 1e-3/thmax**n
        elif 'Zero' in name:
            step = 1e-3
        elif 'Lam' in name:
            step = 1e-3*pd[name]*np.pi/180.     # ~1e-3 deg shift
        else:
            step = 1e-4*pd[name]
        tied = [name]
        if name == '0::A0':     # cubic: A1 & A2 follow A0
            tied = ['0::A0','0::A1','0::A2']
        v0 = pd[name]
        for item in tied: pd[item] = v0+step
        yp = calcProfile(S)
        for item in tied: pd[item] = v0-step
        ym = calcProfile(S)
        for item in tied: pd[item] = v0
        num = (yp-ym)/(2*step)
        sel = np.abs(J[i]) > 0.1*np.max(np.abs(J[i]))
        if 'TThOff' in name:   # mask points where the shift is too small for REAL*4 profiles
            th = np.radians(S['x']/2.)
            sel &= step*th**n > 2e-4
        err = np.linalg.norm(J[i][sel]-num[sel])/np.linalg.norm(num[sel])
        assert err < 0.03, f'{name}: relative error {err:.4f}'

def test_recovery(tmp_path):
    '''refine c1..c3 + Zero (cell & wavelength fixed) against a noiseless pattern
    simulated with known values; the total offset Zero+f(thB) is recovered
    '''
    gpx,h,ph = makeProject(tmp_path)
    truth = [0.06,-0.10,0.04]
    zeroTrue = 0.01
    simulate(gpx,h,truth,zeroTrue)
    Inst = h.data['Instrument Parameters'][0]
    addTerms(Inst,[0.,0.,0.],True)
    Inst['Zero'][1] = 0.
    Inst['Zero'][2] = True
    gpx.set_Controls('cycles',15)
    with quiet():
        gpx.refine()
    Inst = h.data['Instrument Parameters'][0]
    got = G2lat.getTThOffCoeffs(Inst,inst=True)
    assert len(got) == 3
    th = np.radians(np.linspace(1.,40.,200)/2.)
    err = (G2lat.TThOffset(th,got)[0]+Inst['Zero'][1])-(G2lat.TThOffset(th,truth)[0]+zeroTrue)
    assert np.max(np.abs(err)) < 1e-4, f'max offset error {np.max(np.abs(err))}'
    npt.assert_allclose(got,truth,atol=5e-3)
    assert h.residuals['wR'] < 0.1
    # the refined values have esds
    cov = gpx['Covariance']['data']
    assert all(':0:TThOff%d'%n in cov['varyList'] for n in (1,2,3))
    # the refinement output reports the values in the .lst file
    lst = os.path.splitext(gpx.filename)[0]+'.lst'
    with open(lst) as fp:
        assert 'TThOff3' in fp.read()

def test_instprm_gpx_roundtrip(tmp_path):
    'TThOff entries survive reading/writing .instprm files and GPX save/load'
    lines = SYNCH+'TThOff1:0.06\nTThOff2:-0.1\nTThOff3:0.04\n'
    gpx,h,ph = makeProject(tmp_path,'rt',inst=lines)
    Inst = h.data['Instrument Parameters'][0]
    assert G2lat.getTThOffCoeffs(Inst,inst=True) == [0.06,-0.1,0.04]
    assert G2lat.checkTThOff(Inst) == 3
    Inst['TThOff2'][2] = True
    gpx.save()
    gpx2 = G2sc.G2Project(gpx.filename)
    Inst2 = gpx2.histogram(0).data['Instrument Parameters'][0]
    assert {k:Inst2[k] for k in G2lat.getTThOffKeys(Inst2)} == {k:Inst[k] for k in G2lat.getTThOffKeys(Inst)}
    fil = os.path.join(tmp_path,'out.instprm')
    with open(fil,'w') as fp:
        G2fil.WriteInstprm(fp,Inst,{})
    with open(fil) as fp:
        newInst = G2fil.ReadInstprm(fp.readlines(),None)[1][0]
    assert G2lat.getTThOffCoeffs(newInst,inst=True) == [0.06,-0.1,0.04]

def test_refine_rejects_invalid(tmp_path):
    '''invalid TThOff sets and TThOff on TOF data are rejected at refinement
    setup: ReadCheckConstraints, Refine & SeqRefine return an error message (no
    exception) and the .lst file is closed
    '''
    gpx,h,ph = makeProject(tmp_path,Tmin=2.,Tmax=20.,Tstep=0.01)
    Inst = h.data['Instrument Parameters'][0]
    addTerms(Inst,[0.01,0.02,0.03])
    del Inst['TThOff2']
    gpx.set_Controls('cycles',0)
    gpx.save()
    with quiet() as buf, warnings.catch_warnings(record=True) as warns:
        warnings.simplefilter('always',ResourceWarning)
        OK,Rvals = G2stMn.Refine(gpx.filename,DummyDlg())
        gc.collect()
    assert not OK and 'contiguous' in Rvals['msg'] and 'PWDR synch' in Rvals['msg']
    assert 'Refine aborted' in buf.getvalue()
    assert not [w for w in warns if issubclass(w.category,ResourceWarning)]   # .lst file closed
    # GUI & scripting first call ReadCheckConstraints, which returns the error (GUI: error dialog)
    errmsg,warnmsg = G2stIO.ReadCheckConstraints(gpx.filename)
    assert 'contiguous' in errmsg and 'PWDR synch' in errmsg
    with quiet() as buf, pytest.raises(Exception,match='Constraint error'):
        gpx.refine()            # scripting: as for other setup errors found there
    assert 'contiguous' in buf.getvalue()
    # sequential refinement
    gpx.set_Controls('sequential',[h])
    gpx.data['Controls']['data'].setdefault('parmFrozen',{})
    gpx.save()
    with quiet() as buf, warnings.catch_warnings(record=True) as warns:
        warnings.simplefilter('always',ResourceWarning)
        OK,msg = G2stMn.SeqRefine(gpx.filename,None)
        gc.collect()
    assert not OK and 'contiguous' in msg
    assert not [w for w in warns if issubclass(w.category,ResourceWarning)]
    gpx,h,ph = makeProject(tmp_path,'tof',Tmin=5.,Tmax=50.,Tstep=0.001,inst=TOF)
    addTerms(h.data['Instrument Parameters'][0],[0.01])
    gpx.set_Controls('cycles',0)
    gpx.save()
    with quiet():
        OK,Rvals = G2stMn.Refine(gpx.filename,DummyDlg())
    assert not OK and 'constant wavelength' in Rvals['msg']

def test_advisories(tmp_path):
    '''correlation advisory (Lam, cell refined with TThOff) appears on the
    console and in Rvals['msg']; none is produced for TThOff refined with
    Zero only
    '''
    gpx,h,ph = makeProject(tmp_path,Tmin=2.,Tmax=30.,Tstep=0.004)
    simulate(gpx,h,[0.06,-0.1,0.04],0.01)
    Inst = h.data['Instrument Parameters'][0]
    gpx.set_Controls('cycles',1)
    # no advisory: Zero + 3 terms
    addTerms(Inst,[0.,0.,0.],True)
    Inst['Zero'][2] = True
    gpx.save()
    with quiet() as buf:
        OK,Rvals = G2stMn.Refine(gpx.filename,DummyDlg())
    assert OK
    assert '2theta offset' not in buf.getvalue()
    assert '2theta offset' not in Rvals.get('msg','')
    # correlated parameters refined with the TThOff terms
    gpx = G2sc.G2Project(gpx.filename)
    h = gpx.histogram(0)
    h.data['Instrument Parameters'][0]['Lam'][2] = True
    gpx.phase(0).set_refinements({'Cell':True})
    gpx.save()
    with quiet() as buf:
        OK,Rvals = G2stMn.Refine(gpx.filename,DummyDlg())
    for txt in (buf.getvalue(),Rvals['msg']):
        assert 'strongly correlated' in txt
        assert ':0:Lam' in txt and '0::A0' in txt
    # the SVD-tolerance advisory is gone with the 3-term cap
    assert 'SVD tolerance' not in buf.getvalue()
    # scripting refine() prints the advisory too
    gpx = G2sc.G2Project(gpx.filename)
    gpx.histogram(0).data['Instrument Parameters'][0]['Lam'][2] = True
    with quiet() as buf:
        gpx.refine()
    assert 'strongly correlated' in buf.getvalue()

def test_seq_advisory(tmp_path):
    'sequential refinement: each kind of advisory is shown (console & GUI) once'
    gpx,h,ph = makeProject(tmp_path,Tmin=2.,Tmax=20.,Tstep=0.01)
    with quiet():
        h2 = gpx.add_simulated_powder_histogram('second',os.path.join(tmp_path,'synch.instprm'),
            2.,20.,Tstep=0.01,phases=[ph])
    for hist in (h,h2):
        hist.set_offset_poly([0.,0.],refine=True)
        hist.data['Instrument Parameters'][0]['Lam'][2] = True
    gpx.set_Controls('sequential',[h,h2])
    gpx.set_Controls('cycles',1)
    gpx.data['Controls']['data'].setdefault('parmFrozen',{})
    gpx.save()
    with quiet() as buf:
        OK,msgs = G2stMn.SeqRefine(gpx.filename,None)
    assert OK
    assert buf.getvalue().count('strongly correlated') == 1
    assert msgs['TThOff'].count('strongly correlated') == 1 and 'PWDR synch' in msgs['TThOff']
    assert 'similar notes for other histograms' in msgs['TThOff']
    with open(os.path.splitext(gpx.filename)[0]+'.lst') as fp:
        assert fp.read().count('strongly correlated') == 2

def test_svd_dropped_advisory():
    'TThOff terms dropped by or involved in SVD singularities are named by ReportProblems'
    varyList = [':0:Zero',':0:TThOff1',':0:TThOff2',':0:TThOff3',':0:Scale']
    for result in ([None,None,{'psing':[],'SVDsing':[3,2]}],[None,None,{'psing':[3,2]}]):
        Rvals = {}
        with quiet() as buf:
            G2stMn.ReportProblems(result,Rvals,varyList)
        for txt in (buf.getvalue(),Rvals['msg']):
            assert ':0:TThOff3' in txt and ':0:TThOff2' in txt and 'Zero' not in txt

def test_parameter_impact(tmp_path):
    'the parameter impact computation uses a usable step for the TThOff terms'
    gpx,h,ph = makeProject(tmp_path,Tmin=2.,Tmax=30.,Tstep=0.004)
    simulate(gpx,h,[0.06,-0.1,0.04],0.01)
    addTerms(h.data['Instrument Parameters'][0],[0.05,-0.08,0.03])
    with quiet():
        keys,derivCalcs,varyList = gpx.ComputeWorstFit()
    for n in (1,2,3):
        name = ':0:TThOff%d'%n
        assert name in derivCalcs
        assert abs(derivCalcs[name][1]) > 0.

def test_cif_export(tmp_path):
    '''the powder CIF lists the corrected 2theta (Bragg) values point by point
    when the offset polynomial is used and records the coefficients
    '''
    from GSASII.exports import G2export_CIF
    gpx,h,ph = makeProject(tmp_path,Tmin=2.,Tmax=10.,Tstep=0.01)
    c = [0.06,-0.1,0.04]
    simulate(gpx,h,c,0.01)
    with quiet():
        gpx.refine()
    def writeCIF(fname):
        exp = G2export_CIF.ExportPwdrCIF(None)
        exp.currentExportType = 'powder'
        exp.Histograms = {}
        h._SetFromArray(exp)
        exp.Histograms[h.name].update({k:h.data[k] for k in ('Limits','Background')})
        exp.Histograms[h.name]['hId'] = h.id
        exp.Phases = {}
        exp.parmDict = {}
        exp.sigDict = {}
        exp.CIFdate = '2000-01-01T00:00'
        exp.CIFname = 'test'
        exp.author = ''
        exp.seqData = None
        exp.OverallParms = {}
        exp.dirname = str(tmp_path)
        exp.filename = fname
        exp.OpenFile(os.path.join(tmp_path,fname))
        with quiet():
            exp.MasterExporter(histOnly=h.name)
        exp.CloseFile()
        with open(os.path.join(tmp_path,fname)) as fp:
            return fp.read()
    txt = writeCIF('tth.cif')
    assert '0.06, -0.1, 0.04' in txt      # not refined: no esd, %.6g
    assert '_pd_proc_2theta_corrected' in txt
    assert '_pd_proc_2theta_range_min' not in txt
    assert '_pd_meas_2theta_range_min' in txt      # fixed-step measurement range still given
    assert '_gsas_proc_2theta_offset_poly' in txt
    lines = txt.split('_pd_proc_ls_weight')[1].strip().splitlines()
    x = h.data['data'][1][0]
    first = float(lines[0].split()[0])
    tthB = G2lat.TThOffBragg(x[0]-0.01,c)
    assert abs(first-tthB) < 2e-4
    assert abs(tthB-(x[0]-0.01)) > 1e-4   # the correction is visible
    h.data['Instrument Parameters'][0]['TThOff3'][1] = 1.234567e-7
    assert '0.06, -0.1, 1.23457e-07' in writeCIF('small.cif')
    # without the offset polynomial, the fixed-step form is used as before
    G2lat.replaceTThOff(h.data['Instrument Parameters'][0],{})
    txt = writeCIF('notth.cif')
    assert '_pd_proc_2theta_corrected' not in txt
    assert '_gsas_proc_2theta_offset_poly' not in txt
    assert '_pd_proc_2theta_range_min' in txt

def test_csv_export(tmp_path):
    'the histogram CSV export lists the TThOff values like Zero (not rounded to 0.00)'
    gpx,h,ph = makeProject(tmp_path,Tmin=2.,Tmax=10.,Tstep=0.01)
    h.set_offset_poly([0.06,-0.004,0.000123])
    with quiet():
        fil = h.Export(os.path.join(tmp_path,'hist'),'.csv','histogram CSV')
    with open(fil) as fp:
        txt = fp.read()
    for line in ('"Instparm: TThOff1",  0.060000','"Instparm: TThOff2", -0.004000','"Instparm: TThOff3",  0.000123'):
        assert line in txt

#==============================================================================
# scripting API (GSASIIscriptable) & variable descriptions (GSASIIobj)
#==============================================================================
def test_scriptable_set_get(tmp_path):
    'G2PwdrData.set_offset_poly & get_offset_poly, incl. validation errors'
    gpx,h,ph = makeProject(tmp_path,Tmin=2.,Tmax=20.,Tstep=0.01)
    Inst = h.data['Instrument Parameters'][0]
    assert h.get_offset_poly() == {'no. coeffs':0,'coeffs':[],'refine':[]}
    h.set_offset_poly([0.01,-0.02,0.003],refine=[True,False,True])
    assert h.get_offset_poly() == {'no. coeffs':3,'coeffs':[0.01,-0.02,0.003],'refine':[True,False,True]}
    assert Inst['TThOff2'] == [-0.02,-0.02,False]
    Inst['TThOff1'][1] = 0.011      # as after a refinement
    h.set_offset_poly(nterms=1)     # highest terms removed
    h.set_offset_poly(nterms=3)     # term kept, two added
    assert G2lat.getTThOffKeys(Inst) == ['TThOff%d'%n for n in range(1,4)]
    assert Inst['TThOff1'] == [0.01,0.011,True]
    assert Inst['TThOff3'] == [0.,0.,False]
    h.set_offset_poly(nterms=2,refine=True)    # highest terms removed
    assert h.get_offset_poly() == {'no. coeffs':2,'coeffs':[0.011,0.0],'refine':[True,True]}
    assert Inst['TThOff1'][0] == 0.01           # initial value kept
    h.set_offset_poly(refine=False)
    assert h.get_offset_poly()['refine'] == [False,False]
    h.set_offset_poly(np.array([0.1,0.2]),refine=np.array([True,False]))
    assert Inst['TThOff2'] == [0.2,0.2,False] and type(Inst['TThOff2'][1]) is float
    h.set_offset_poly(G2lat.TThOffMAXN*[0.001])
    assert G2lat.checkTThOff(Inst) == G2lat.TThOffMAXN
    h.set_offset_poly([])
    assert G2lat.getTThOffKeys(Inst) == []
    # errors: nothing is changed
    h.set_offset_poly([0.01,0.02])
    before = {k:list(Inst[k]) for k in G2lat.getTThOffKeys(Inst)}
    for kwargs,msg in [
            (dict(nterms=G2lat.TThOffMAXN+1),'Too many'),
            (dict(coeffs=(G2lat.TThOffMAXN+1)*[0.]),'Too many'),
            (dict(coeffs=[0.1,0.2],nterms=3),'2 2theta offset coefficients supplied for 3'),
            (dict(coeffs=[0.1,0.2],refine=[True]),'1 2theta offset refine flags'),
            (dict(coeffs=['a']),'Invalid value'),
            (dict(coeffs=[np.nan]),'Invalid value'),
            (dict(coeffs=[True]),'Invalid value'),
            (dict(coeffs=0.1),'coeffs must be a list'),
            (dict(coeffs=[0.1,0.2],refine='no'),'refine a bool or a list'),
            (dict(coeffs=[0.1,0.2],refine=['yes','no']),'refine a bool or a list'),
            (dict(nterms=-1),'Invalid number'),
            (dict(nterms='x'),'Invalid number'),
            ]:
        with pytest.raises(ValueError,match=msg):
            h.set_offset_poly(**kwargs)
        assert {k:Inst[k] for k in G2lat.getTThOffKeys(Inst)} == before
    # an invalid set of terms must be replaced explicitly
    Inst['TThOff4'] = [0.,0.,False]
    with pytest.raises(ValueError,match='contiguous'):
        h.get_offset_poly()
    with pytest.raises(ValueError,match='specify nterms or coeffs'):
        h.set_offset_poly(refine=True)
    h.set_offset_poly(nterms=2)
    assert G2lat.getTThOffKeys(Inst) == ['TThOff1','TThOff2']
    # not allowed for TOF
    gpx,h,ph = makeProject(tmp_path,'tof',Tmin=5.,Tmax=50.,Tstep=0.001,inst=TOF)
    with pytest.raises(ValueError,match='constant wavelength'):
        h.set_offset_poly([0.01])
    h.set_offset_poly([])       # nothing to remove: OK
    assert h.get_offset_poly()['no. coeffs'] == 0

def test_scriptable_refinements(tmp_path):
    "'2theta offset' in set_refinements/clear_refinements/do_refinements"
    gpx,h,ph = makeProject(tmp_path,Tmin=2.,Tmax=20.,Tstep=0.01)
    Inst = h.data['Instrument Parameters'][0]
    h.set_refinements({'2theta offset':{'no. coeffs':3}})      # refine=True by default
    assert h.get_offset_poly() == {'no. coeffs':3,'coeffs':[0.,0.,0.],'refine':[True,True,True]}
    h.set_refinements({'2theta offset':{'coeffs':[0.05,-0.08,0.02],'refine':[True,True,False]}})
    assert h.get_offset_poly() == {'no. coeffs':3,'coeffs':[0.05,-0.08,0.02],'refine':[True,True,False]}
    h.clear_refinements({'2theta offset':True})     # flags cleared, terms kept
    assert h.get_offset_poly() == {'no. coeffs':3,'coeffs':[0.05,-0.08,0.02],'refine':[False,False,False]}
    h.set_refinements({'2theta offset':True})
    assert h.get_offset_poly()['refine'] == [True,True,True]
    h.set_refinements({'2theta offset':False})
    assert h.get_offset_poly()['refine'] == [False,False,False]
    h.set_refinements({'2theta offset':h.get_offset_poly()})   # round trip of the dict
    assert h.get_offset_poly()['coeffs'] == [0.05,-0.08,0.02]
    # flags via 'Instrument Parameters'; undefined names give a clear error
    h.set_refinements({'Instrument Parameters':['Zero','TThOff2']})
    assert Inst['TThOff2'][2] and Inst['Zero'][2] and not Inst['TThOff1'][2]
    h.clear_refinements({'Instrument Parameters':['TThOff2']})
    assert not Inst['TThOff2'][2]
    for func in (h.set_refinements,h.clear_refinements):    # KeyError as before, with a clearer message
        with pytest.raises(KeyError,match='TThOff4 is not defined.*set_offset_poly'):
            func({'Instrument Parameters':['TThOff4']})
        with pytest.raises(KeyError,match='NoSuchKey is not defined'):
            func({'Instrument Parameters':['NoSuchKey']})
    h.set_refinements({'2theta offset':np.False_})      # numpy bool values are accepted
    assert h.get_offset_poly()['refine'] == [False,False,False]
    for value,msg in [({'nterms':2},'Invalid'),(3,'must be True, False or a dict'),
                      ('yes','must be True, False or a dict'),({'refine':'no'},'refine a bool or a list'),
                      ({'no. coeffs':G2lat.TThOffMAXN+1},'Too many')]:
        with pytest.raises(ValueError,match=msg):
            h.set_refinements({'2theta offset':value})
    assert h.get_offset_poly()['coeffs'] == [0.05,-0.08,0.02]
    h.set_refinements({'2theta offset':{'no. coeffs':0}})
    assert G2lat.getTThOffKeys(Inst) == []
    with pytest.raises(ValueError,match='No 2theta offset terms'):
        h.set_refinements({'2theta offset':True})
    h.clear_refinements({'2theta offset':True})     # nothing defined: no-op
    # project level, 'once': terms refined in this step only
    assert G2sc.G2PwdrData.is_valid_refinement_key('2theta offset')
    gpx.set_Controls('cycles',1)
    with quiet():
        gpx.do_refinements([{'once':{'2theta offset':{'no. coeffs':2}}}])
    varyList = gpx['Covariance']['data']['varyList']
    assert ':0:TThOff1' in varyList and ':0:TThOff2' in varyList
    assert h.get_offset_poly()['refine'] == [False,False]
    # TOF: cannot be set
    gpx,h,ph = makeProject(tmp_path,'tof',Tmin=5.,Tmax=50.,Tstep=0.001,inst=TOF)
    for value in ({'no. coeffs':1},True,False):
        with pytest.raises(ValueError,match='constant wavelength'):
            h.set_refinements({'2theta offset':value})
    h.clear_refinements({'2theta offset':True})     # nothing to clear: no-op

def test_scriptable_mixed_project(tmp_path):
    '''project-level '2theta offset' with CW and TOF histograms: an error is
    raised before any histogram is changed; histogram= selects the CW ones
    '''
    gpx,h,ph = makeProject(tmp_path,Tmin=2.,Tmax=20.,Tstep=0.01)
    ip = os.path.join(tmp_path,'tof.instprm')
    with open(ip,'w') as fp: fp.write(TOF)
    with quiet():
        h2 = gpx.add_simulated_powder_histogram('second',os.path.join(tmp_path,'synch.instprm'),
            2.,20.,Tstep=0.01,phases=[ph])
        htof = gpx.add_simulated_powder_histogram('tof',ip,5.,50.,Tstep=0.001,phases=[ph])
    h.set_offset_poly([0.01,0.02])
    def state():
        return [copy.deepcopy(hist.data['Instrument Parameters'][0]) for hist in gpx.histograms()]
    before = state()
    for value in ({'no. coeffs':3},{'coeffs':[0.1]},False):
        with pytest.raises(ValueError,match='constant wavelength.*PWDR tof.*histogram='):
            gpx.set_refinement({'set':{'2theta offset':value}})
        assert state() == before
        with pytest.raises(ValueError,match='constant wavelength'):
            gpx.do_refinements([{'set':{'2theta offset':value}}])
        assert state() == before
    # CW histograms only, but True fails for 'second' (no terms): nothing is changed
    with pytest.raises(ValueError,match='No 2theta offset terms defined for PWDR second'):
        gpx.set_refinement({'set':{'2theta offset':True}},histogram=[h,h2])
    assert state() == before
    # other keys in the same call are not applied either
    with pytest.raises(ValueError):
        gpx.set_refinement({'set':{'2theta offset':True,'Instrument Parameters':['Zero']}})
    assert state() == before
    gpx.set_refinement({'set':{'2theta offset':{'no. coeffs':2}}},histogram=[h,h2])
    assert h.get_offset_poly() == {'no. coeffs':2,'coeffs':[0.01,0.02],'refine':[True,True]}
    assert h2.get_offset_poly() == {'no. coeffs':2,'coeffs':[0.,0.],'refine':[True,True]}
    gpx.set_refinement({'clear':{'2theta offset':True}})     # all histograms: no error for TOF
    assert h.get_offset_poly()['refine'] == h2.get_offset_poly()['refine'] == [False,False]
    assert htof.get_offset_poly()['no. coeffs'] == 0

def test_scriptable_profile(tmp_path):
    'SaveProfile/LoadProfile round trip with replace semantics; validation'
    gpx,h,ph = makeProject(tmp_path,Tmin=2.,Tmax=20.,Tstep=0.01)
    h2 = gpx.add_simulated_powder_histogram('second',os.path.join(tmp_path,'synch.instprm'),
        2.,20.,Tstep=0.01,phases=[ph])
    Inst = h.data['Instrument Parameters'][0]
    Inst2 = h2.data['Instrument Parameters'][0]
    h.set_offset_poly([0.06,-0.1,0.04],refine=True)
    Inst['U'][1] = 1.25
    fil = os.path.join(tmp_path,'saved.instprm')
    with quiet():
        h.SaveProfile(fil)
    with open(fil) as fp:
        txt = fp.read()
    assert 'TThOff1:0.06\n' in txt and 'TThOff3:0.04\n' in txt
    h2.set_offset_poly([1.,2.,3.],refine=True)       # replaced, not merged
    Sample2 = h2.data['Sample Parameters']
    Sample2['DisplaceX'][0] = 12.5
    Sample2['Type'] = 'Bragg-Brentano'
    h2.LoadProfile(fil)
    Inst2 = h2.data['Instrument Parameters'][0]
    assert h2.get_offset_poly() == {'no. coeffs':3,'coeffs':[0.06,-0.1,0.04],'refine':[False,False,False]}
    assert Inst2['U'] == [1.25,1.25,False]
    assert set(Inst2) == set(Inst)
    for key in Inst:
        assert Inst2[key][1] == Inst[key][1], key
    assert Sample2['DisplaceX'][0] == 12.5 and Sample2['Type'] == 'Bragg-Brentano'   # unchanged
    # an instprm file without the terms removes them
    h2.LoadProfile(os.path.join(tmp_path,'synch.instprm'))
    assert G2lat.getTThOffKeys(h2.data['Instrument Parameters'][0]) == []
    # invalid terms in the file: error, histogram not changed
    fil = os.path.join(tmp_path,'bad.instprm')
    with open(fil,'w') as fp:
        fp.write(SYNCH+'TThOff1:0.1\nTThOff3:0.3\n')
    with pytest.raises(ValueError,match='contiguous'):
        h2.LoadProfile(fil)
    assert h2.get_offset_poly()['coeffs'] == []
    fil = os.path.join(tmp_path,'badtof.instprm')
    with open(fil,'w') as fp:
        fp.write(TOF+'TThOff1:0.1\n')
    with pytest.raises(ValueError,match='constant wavelength'):
        h2.LoadProfile(fil)
    # copyHistParms copies the whole set of terms
    h.set_offset_poly([0.07])
    h2.set_offset_poly([0.1,0.2,0.3])
    with quiet():
        gpx.copyHistParms(h,[h2],['Instrument Parameters'])
    h2 = gpx.histogram('PWDR second')
    assert h2.get_offset_poly()['coeffs'] == [0.07]

def test_descriptions():
    'variable descriptions for TThOff1...TThOffN only'
    for n in range(1,G2lat.TThOffMAXN+1):
        assert G2obj.getDescr('TThOff%d'%n).startswith('2theta offset polynomial coef. c%d '%n)
    for name in ('TThOff0','TThOff%d'%(G2lat.TThOffMAXN+1),'TThOff10','TThOff','TThOff1x'):
        assert G2obj.getDescr(name) is None
    # no other description matches these names & the TThOff description matches nothing else
    G2obj.CompileVarDesc()
    for key in G2obj.reVarDesc:
        if 'TThOff' in key.pattern:
            tthKey = key
        else:
            assert not key.match('TThOff1'), key.pattern
    names = ['Zero','Lam','Lam1','Lam2','Polariz.','U','V','W','X','Y','Z','SH/L','Azimuth','Shift',
        'Transparency','DisplaceX','DisplaceY','Absorption','Scale','Back;0','Tmin','Tmax','TwinFr',
        'Thickness','Temperature','difC','difA','difB','alpha','beta-0','sig-1','2-theta','fltPath',
        'I(L2)/I(L1)','A0','D11','eA','Size;i','Mustrain;i','Extinction','LayerDisp']
    assert not [name for name in names if tthKey.match(name)]
