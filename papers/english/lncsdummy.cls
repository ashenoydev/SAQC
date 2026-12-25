%% lncsdummy.cls -- LNCS-style class replicating the layout of the ICCSA/LNCS
%% chapter "An Approach for Team Formation Using Modified Grey Wolf Optimizer".
%% Page 155 x 235 mm, text area 122 x 193 mm, 10pt Computer Modern, 12pt leading.
%% This is an independent re-implementation (NOT Springer's llncs.cls).
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{lncsdummy}[2026/10/14 LNCS-look dummy class]
\DeclareOption*{\PassOptionsToClass{\CurrentOption}{article}}
\ProcessOptions\relax
\LoadClass[10pt,twoside]{article}

% ---------- page geometry (matches LNCS: 155x235 mm, 122x193 mm text) ----------
\RequirePackage[paperwidth=155mm,paperheight=235mm,
  textwidth=122mm,textheight=193mm,centering,
  headheight=12pt,headsep=8mm]{geometry}
\RequirePackage{amsmath,amssymb,amsthm,booktabs,graphicx,url}
\RequirePackage[expansion=false]{microtype}
\RequirePackage{fancyhdr}
\RequirePackage[font=small,labelfont=bf,labelsep=period]{caption}
\captionsetup[table]{position=above,skip=6pt}
\captionsetup[figure]{position=below,skip=6pt}

% ---------- basic typography ----------
\setlength{\parindent}{15pt}
\setlength{\parskip}{0pt plus 0.1pt}
\renewcommand{\baselinestretch}{1}
\linespread{1}\selectfont
\AtBeginDocument{\normalsize\setlength{\baselineskip}{12pt}}
\renewcommand\normalsize{\@setfontsize\normalsize\@xpt{12}%
  \abovedisplayskip 10\p@ \@plus2\p@ \@minus5\p@
  \abovedisplayshortskip \z@ \@plus3\p@
  \belowdisplayshortskip 6\p@ \@plus3\p@ \@minus3\p@
  \belowdisplayskip \abovedisplayskip
  \let\@listi\@listI}
\renewcommand\small{\@setfontsize\small\@ixpt{11}%
  \abovedisplayskip 8.5\p@ \@plus3\p@ \@minus4\p@
  \belowdisplayskip \abovedisplayskip
  \abovedisplayshortskip \z@ \@plus2\p@
  \belowdisplayshortskip 4\p@ \@plus2\p@ \@minus2\p@}
\renewcommand\footnotesize{\@setfontsize\footnotesize\@viiipt{9.5}%
  \abovedisplayskip 6\p@ \@plus2\p@ \@minus4\p@
  \belowdisplayskip \abovedisplayskip}
\renewcommand\large{\@setfontsize\large\@xiipt{14}}
\renewcommand\Large{\@setfontsize\Large{14.4}{17}}
\normalsize
\widowpenalty=10000 \clubpenalty=10000 \raggedbottom
\setlength{\footnotesep}{6.65pt}
\setlength{\skip\footins}{9pt plus 4pt minus 2pt}

% ---------- sectioning ----------
\setcounter{secnumdepth}{3}
\renewcommand\thesection{\arabic{section}}
\renewcommand\thesubsection{\thesection.\arabic{subsection}}
\renewcommand\thesubsubsection{\thesubsection.\arabic{subsubsection}}
\def\@seccntformat#1{\csname the#1\endcsname\quad}
\renewcommand\section{\@startsection{section}{1}{\z@}%
  {-18\p@ \@plus -4\p@ \@minus -4\p@}{12\p@ \@plus 4\p@ \@minus 4\p@}%
  {\normalfont\large\bfseries\boldmath\rightskip=\z@ \@plus 8em\pretolerance=10000 }}
\renewcommand\subsection{\@startsection{subsection}{2}{\z@}%
  {-18\p@ \@plus -4\p@ \@minus -4\p@}{8\p@ \@plus 4\p@ \@minus 4\p@}%
  {\normalfont\normalsize\bfseries\boldmath\rightskip=\z@ \@plus 8em\pretolerance=10000 }}
\renewcommand\subsubsection{\@startsection{subsubsection}{3}{\z@}%
  {-18\p@ \@plus -4\p@ \@minus -4\p@}{-0.5em \@plus -0.22em \@minus -0.1em}%
  {\normalfont\normalsize\bfseries\boldmath}}
\renewcommand\paragraph{\@startsection{paragraph}{4}{\z@}%
  {-12\p@ \@plus -4\p@ \@minus -4\p@}{-0.5em \@plus -0.22em \@minus -0.1em}%
  {\normalfont\normalsize\itshape}}

% ---------- lists: en-dash bullets as in the paper ----------
\renewcommand\labelitemi{\normalfont\bfseries --}
\renewcommand\labelitemii{\normalfont\bfseries --}
\setlength{\leftmargini}{\parindent}
\setlength{\labelsep}{.5em}
\def\@listI{\leftmargin\leftmargini \topsep 8\p@ \@plus 2\p@ \@minus 4\p@
  \parsep \z@ \itemsep \z@ \@plus .5\p@}
\let\@listi\@listI \@listi

% ---------- theorem-like environments (bold head, italic body) ----------
\newtheoremstyle{lncs}{8pt plus 2pt minus 2pt}{8pt plus 2pt minus 2pt}{\itshape}{}%
  {\bfseries}{.}{ }{\thmname{#1}\thmnumber{ #2}\thmnote{ (#3)}}
\theoremstyle{lncs}
\newtheorem{theorem}{Theorem}
\newtheorem{definition}{Definition}
\newtheorem{lemma}{Lemma}
\newtheorem{proposition}{Proposition}
\newtheorem{corollary}{Corollary}
\newtheorem{example}{Example}
\newtheorem{remark}{Remark}

% ---------- title block ----------
\newcommand{\titlerunning}[1]{\gdef\lncs@titlerunning{#1}}
\newcommand{\authorrunning}[1]{\gdef\lncs@authorrunning{#1}}
\gdef\lncs@titlerunning{}\gdef\lncs@authorrunning{}
\newcommand{\institute}[1]{\gdef\lncs@institute{#1}}
\gdef\lncs@institute{}
\newcommand{\email}[1]{{\ttfamily #1}}
\newcommand{\corrmark}{{}^{(\boxtimes)}}   % corresponding-author mark
\newcommand{\keywords}[1]{\par\vskip 8pt\begingroup\small\leftskip=1cm\rightskip=1cm\noindent\textbf{Keywords:} #1\par\endgroup\vskip 6pt}
\newcommand{\lncs@copyright}{\copyright\ The Author(s), under exclusive license to
  Springer Nature Switzerland AG 2027}
\newcommand{\conferenceinfo}[1]{\gdef\lncs@confinfo{#1}}
\gdef\lncs@confinfo{}
\renewcommand\maketitle{\par
  \begingroup
  \renewcommand\thefootnote{\fnsymbol{footnote}}
  \def\@makefnmark{\hbox to\z@{$\m@th^{\@thefnmark}$\hss}}
  \newpage\global\@topnum\z@
  \thispagestyle{lncstitle}%
  \vspace*{14pt}
  \begin{center}
    {\Large\bfseries\boldmath \@title \par}\vskip 21pt
    {\normalsize \@author \par}\vskip 17pt
    {\small \lncs@institute \par}
  \end{center}
  \vskip 12pt
  \endgroup
  \setcounter{footnote}{0}
  \global\let\thanks\relax\global\let\maketitle\relax}
\renewenvironment{abstract}{%
  \list{}{\advance\topsep by0.35cm\relax\small
    \leftmargin=1cm \labelwidth=\z@ \listparindent=\z@ \itemindent\listparindent
    \rightmargin\leftmargin}\item[\hskip\labelsep\bfseries Abstract.]}
  {\endlist}
% inside \keywords use \sep to get the centered dot used in LNCS
\newcommand{\keywordsep}{\ \textperiodcentered\ }

% ---------- headers / footers ----------
\fancypagestyle{lncsheadings}{\fancyhf{}\renewcommand{\headrulewidth}{0pt}
  \fancyhead[LE]{\small\thepage\hspace{1.6cm}\lncs@authorrunning}
  \fancyhead[RO]{\small\lncs@titlerunning\hspace{1.6cm}\thepage}}
\fancypagestyle{lncstitle}{\fancyhf{}\renewcommand{\headrulewidth}{0pt}
  \fancyfoot[C]{\footnotesize\begin{minipage}{\textwidth}\raggedright
    \lncs@copyright\\ \lncs@confinfo\end{minipage}}}
\pagestyle{lncsheadings}

% ---------- bibliography: 8pt, hanging, numbered "1." ----------
\renewcommand\@biblabel[1]{#1.}
\renewenvironment{thebibliography}[1]
  {\section*{References}\footnotesize
   \list{\@biblabel{\@arabic\c@enumiv}}{\settowidth\labelwidth{\@biblabel{#1}}%
     \leftmargin\labelwidth \advance\leftmargin\labelsep
     \itemsep 0pt plus .5pt \parsep 0pt
     \usecounter{enumiv}\let\p@enumiv\@empty\renewcommand\theenumiv{\@arabic\c@enumiv}}%
   \sloppy\clubpenalty4000\@clubpenalty\clubpenalty\widowpenalty4000\sfcode`\.\@m}
  {\def\@noitemerr{\@latex@warning{Empty `thebibliography' environment}}\endlist}
\newenvironment{acknowledgement}{\par\addvspace{17pt}\small\noindent\textbf{Acknowledgement.}}{\par}
\endinput
